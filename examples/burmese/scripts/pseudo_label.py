"""Label untranscribed Burmese audio (VOA radio) with Nara SAR, for Whistle training (tier 3).

Nara SAR (Apache-2.0, fine-tuned Omnilingual CTC-300M) runs on CPU. Every clip gets a confidence: the mean
top-token probability over the CTC frames that emit a character. Keep the confident ones when merging:
prepare_data.py --extra <out>/pseudo.jsonl --min-confidence X.

    # 1. calibrate: label FLEURS test (has references) to see which confidence gives which CER
    python examples/burmese/scripts/pseudo_label.py --jsonl data/real/test.jsonl --out data/calibration

    # 2. label VOA shards (resumable: re-run the same command to continue)
    python examples/burmese/scripts/pseudo_label.py --shards 0-9 --out data/voa --workers 6 --threads 4

    # 3. label your own recordings: any length, cut at quiet points into 5-15 s chunks (resumable too)
    python examples/burmese/scripts/pseudo_label.py --audio-dir ~/recordings --out data/mine --name mine

VOA Burmese is U.S. government work (17 U.S.C. 105, public domain), but contractor-voiced segments, agency clips and
music beds may not be: check before shipping commercial weights. The model card reports no held-out accuracy, so
calibrate (step 1) before trusting any threshold.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import RATE, clean, decode, list_shards, tar_rows  # noqa: E402

NARA_REPO = "YeeNyunn/nara-sar"
NARA_FILES = ["onnx/acoustic.onnx", "language.lm", "sar.json", "tokenizer.model", "transcribe.py", "sar_decoder.py",
              "sar_syllables.py", "LICENSE", "NOTICE", "SHA256SUMS"]
VOA = {"voa1": "freococo/voa_myanmar_asr_audio_1", "voa2": "freococo/voa_myanmar_asr_audio_2"}


def fetch_model(model_dir):
    """Download the INT8 Nara SAR runner once and check it against the release's SHA256SUMS."""
    from huggingface_hub import hf_hub_download
    for name in NARA_FILES:
        if not os.path.exists(os.path.join(model_dir, name)):
            print(f"  fetch {NARA_REPO}/{name}", flush=True)
            hf_hub_download(NARA_REPO, name, local_dir=model_dir)
    sums = {}
    with open(os.path.join(model_dir, "SHA256SUMS"), encoding="utf-8") as handle:
        for line in handle:
            digest, _, name = line.strip().partition("  ")
            sums[name.lstrip("*")] = digest
    for name in NARA_FILES:
        if name in sums:
            h = hashlib.sha256()
            with open(os.path.join(model_dir, name), "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != sums[name]:
                raise SystemExit(f"{model_dir}/{name} does not match SHA256SUMS; delete it and re-run")


AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".oga", ".m4a", ".mp4", ".aac", ".webm", ".wma", ".amr")
FRAME = 320  # 20 ms at 16 kHz


def read_any(path):
    """16 kHz mono float32 from any audio file: libsndfile first, PyAV (bundled ffmpeg) for m4a/aac/webm/amr."""
    try:
        with open(path, "rb") as handle:
            return decode(handle.read())
    except Exception as first:  # noqa: BLE001 - fall through to PyAV
        try:
            import av
        except ImportError:
            raise RuntimeError(f"{path}: {first}; for m4a/aac/webm/amr install PyAV: uv pip install av") from None
        import soxr
        parts, rate = [], None
        with av.open(path) as container:
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                data = frame.to_ndarray().astype(np.float32)
                if data.dtype.kind in "iu" or np.abs(data).max(initial=0) > 1.5:
                    data /= 32768.0
                parts.append(data.reshape(-1, frame.samples).mean(0) if data.ndim > 1 else data)
                rate = frame.sample_rate
        samples = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return soxr.resample(samples, rate, RATE, quality="HQ").astype(np.float32) if rate != RATE else samples


def segment(samples, min_seconds=5.0, max_seconds=15.0, min_voiced=0.3):
    """[(start, end)] sample ranges, each cut in the middle of the longest pause between min and max seconds (the
    quietest 200 ms when there is no pause), edges trimmed of silence and chunks that are mostly silence dropped.
    Deterministic, so resumed runs produce the same chunk keys."""
    frames = len(samples) // FRAME
    if frames == 0:
        return []
    energy = 10 * np.log10(np.mean(samples[:frames * FRAME].reshape(frames, FRAME) ** 2, axis=1) + 1e-10)
    smooth = np.convolve(energy, np.ones(10) / 10, mode="same")
    threshold = max(np.percentile(energy, 10) + 10.0, -60.0)  # 10 dB over the noise floor
    voiced = energy > threshold
    lo, hi = int(min_seconds * 50), int(max_seconds * 50)
    cuts, start = [], 0
    while frames - start > hi:
        silent = ~voiced[start + lo:start + hi]
        edges = np.flatnonzero(np.diff(np.concatenate(([0], silent.astype(np.int8), [0]))))
        runs = list(zip(edges[::2], edges[1::2]))  # [begin, end) of each pause inside the window
        if runs and max(b - a for a, b in runs) >= 5:  # a pause of 100 ms or more
            a, b = max(runs, key=lambda run: run[1] - run[0])
            cut = start + lo + (a + b) // 2
        else:
            cut = start + lo + int(np.argmin(smooth[start + lo:start + hi]))
        cuts.append((start, cut))
        start = cut
    cuts.append((start, frames))
    chunks = []
    for a, b in cuts:
        speech = np.flatnonzero(voiced[a:b])
        if len(speech) == 0:
            continue
        a2, b2 = max(a, a + speech[0] - 5), min(b, a + speech[-1] + 6)  # keep 100 ms of padding
        if b2 - a2 >= 50 and voiced[a2:b2].mean() >= min_voiced:
            chunks.append((a2 * FRAME, b2 * FRAME))
    return chunks


def audio_files(root):
    for folder, _, names in sorted(os.walk(root)):
        for name in sorted(names):
            if name.lower().endswith(AUDIO_EXTENSIONS):
                yield os.path.join(folder, name)


def file_key(root, path):
    stem = os.path.splitext(os.path.relpath(path, root))[0]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)


_session = _decoder = _runner = None


def _init(model_dir, threads):
    global _session, _decoder, _runner
    import onnxruntime as ort
    sys.path.insert(0, os.path.abspath(model_dir))
    import sar_decoder
    import transcribe as runner
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    _session = ort.InferenceSession(os.path.join(model_dir, "onnx", "acoustic.onnx"), options,
                                    providers=["CPUExecutionProvider"])
    _decoder, _runner = sar_decoder.Decoder(model_dir), runner


def _label(samples):
    """(text, confidence) for 16 kHz float32 samples, using Nara's own chunking, normalisation and beam decoder."""
    texts, probs = [], []
    for start, end in _runner.chunks(samples):
        values = _runner.normalize(samples[start:end])
        if not np.any(np.abs(values) > 1e-5):
            continue
        logits = _session.run(None, {"audio": values[None]})[0][0].astype(np.float64)
        logp = logits - logits.max(1, keepdims=True)
        logp -= np.log(np.exp(logp).sum(1, keepdims=True))
        best = logp.argmax(1)
        emitting = best != 0  # blank id 0
        probs.extend(np.exp(logp[emitting, best[emitting]]).tolist())
        text = _decoder.decode(_runner.top_rows(logits)).strip()
        if text:
            texts.append(text)
    return " ".join(texts), (float(np.mean(probs)) if probs else 0.0)


def _work(item):
    key, sound, reference, meta, out_wav = item
    import soundfile as sf
    if isinstance(sound, np.ndarray):
        samples = sound
    else:
        try:
            samples = decode(sound)
        except Exception as error:  # noqa: BLE001
            return {"key": key, "error": f"decode: {error}"}
    seconds = len(samples) / RATE
    if not 1.0 <= seconds <= 30.0:
        return {"key": key, "error": "length"}
    started = time.perf_counter()
    text, confidence = _label(samples)
    row = {"key": key, "text": text, "confidence": round(confidence, 4), "seconds": round(seconds, 3),
           "chars_per_second": round(len(text.replace(" ", "")) / seconds, 2),
           "label_seconds": round(time.perf_counter() - started, 3)}
    if reference is not None:
        row["reference"] = reference
    if out_wav and text:
        sf.write(out_wav, samples, RATE, subtype="PCM_16")
    for field in ("broadcast_date", "url", "origin", "start", "end"):
        if meta and field in meta:
            row[field] = meta[field]
    return row


def parse_shards(spec, total):
    picked = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        picked.update(range(int(lo), int(hi or lo) + 1))
    return sorted(i for i in picked if 0 <= i < total)


def calibration_report(rows):
    from cactus.model.whistle_finetune import errors
    scored = []
    for row in rows:
        if "reference" in row and "text" in row:
            edits, units = errors(row["reference"], row["text"], "my")
            scored.append((row["confidence"], edits, units))
    if not scored:
        return
    scored.sort()
    edits, units = sum(s[1] for s in scored), sum(s[2] for s in scored)
    print(f"\noverall CER {edits / max(units, 1):.2%} on {len(scored)} clips")
    print("keep clips with confidence >= t:   t      kept   CER of kept")
    for t in (0.0, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97):
        kept = [s for s in scored if s[0] >= t]
        if kept:
            e, u = sum(s[1] for s in kept), sum(s[2] for s in kept)
            print(f"{'':34}{t:<7}{len(kept) / len(scored):>5.0%}   {e / max(u, 1):.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(VOA), default="voa1",
                        help="voa1: ~3,267 h in 122 shards of ~0.5 GB; voa2: ~420 h in 2 shards of ~12 GB")
    parser.add_argument("--shards", default="0", help="shard indices, e.g. 0-9 or 0,5,7")
    parser.add_argument("--jsonl", help="label this JSONL instead (rows with \"text\" are scored: calibration)")
    parser.add_argument("--audio-dir", help="label every audio file under this folder (any length; cut into chunks)")
    parser.add_argument("--name", default="mine", help="source name for --audio-dir rows and clip folder")
    parser.add_argument("--min-chunk", type=float, default=5.0, help="--audio-dir: shortest cut point, seconds")
    parser.add_argument("--max-chunk", type=float, default=15.0, help="--audio-dir: longest chunk, seconds")
    parser.add_argument("--out", default="data/voa")
    parser.add_argument("--limit", type=int, default=0, help="stop after N clips")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    parser.add_argument("--threads", type=int, default=4, help="ONNX threads per worker")
    parser.add_argument("--digits", choices=("burmese", "ascii", "keep"), default="burmese")
    parser.add_argument("--model-dir", default="data/models/nara-sar")
    args = parser.parse_args()

    fetch_model(args.model_dir)
    os.makedirs(args.out, exist_ok=True)
    calibrating = bool(args.jsonl)
    out_jsonl = os.path.join(args.out, "calibration.jsonl" if calibrating else "pseudo.jsonl")
    done = set()
    if os.path.exists(out_jsonl) and not calibrating:
        with open(out_jsonl, encoding="utf-8") as handle:
            done = {json.loads(line)["key"] for line in handle if line.strip()}
        print(f"  resume {len(done)} clips already labelled in {out_jsonl}")

    if calibrating:
        root = os.path.dirname(os.path.abspath(args.jsonl))

        def items():
            with open(args.jsonl, encoding="utf-8") as handle:
                for k, line in enumerate(handle):
                    if args.limit and k >= args.limit:
                        return
                    row = json.loads(line)
                    with open(os.path.join(root, row["audio"]), "rb") as audio:
                        yield row["audio"], audio.read(), row.get("text"), None, None
        source = "calibration"
    elif args.audio_dir:
        root = os.path.abspath(os.path.expanduser(args.audio_dir))
        files = list(audio_files(root))
        print(f"  {len(files)} audio files under {root}")
        source = args.name
        clips = os.path.join(args.out, "clips", source)
        os.makedirs(clips, exist_ok=True)

        def items():
            count = 0
            for path in files:
                try:
                    samples = read_any(path)
                except Exception as error:  # noqa: BLE001 - report and keep going
                    print(f"  skip {path}: {error}")
                    continue
                spans = segment(samples, args.min_chunk, args.max_chunk)
                print(f"  {os.path.relpath(path, root)}: {len(samples) / RATE / 60:.1f} min -> {len(spans)} chunks",
                      flush=True)
                for index, (a, b) in enumerate(spans):
                    key = f"{file_key(root, path)}_{index:05d}"
                    if key in done:
                        continue
                    meta = {"origin": os.path.relpath(path, root), "start": round(a / RATE, 2),
                            "end": round(b / RATE, 2)}
                    yield key, samples[a:b].copy(), None, meta, os.path.join(clips, f"{key}.wav")
                    count += 1
                    if args.limit and count >= args.limit:
                        return
    else:
        repo = VOA[args.dataset]
        shards = list_shards(repo)
        picked = [shards[i] for i in parse_shards(args.shards, len(shards))]
        print(f"  {repo}: {len(picked)} of {len(shards)} shards")
        clips = os.path.join(args.out, "clips", args.dataset)
        os.makedirs(clips, exist_ok=True)

        def items():
            for key, sound, _, meta in tar_rows({"repo": repo}, args.limit, picked):
                if key not in done:
                    yield key, sound, None, meta, os.path.join(clips, f"{key}.wav")
        source = args.dataset

    rows, started, audio_seconds, errors_seen = [], time.perf_counter(), 0.0, 0
    with open(out_jsonl, "w" if calibrating else "a", encoding="utf-8") as handle, \
            concurrent.futures.ProcessPoolExecutor(args.workers, initializer=_init,
                                                   initargs=(args.model_dir, args.threads)) as pool:
        pending = set()

        def drain(block):
            nonlocal audio_seconds, errors_seen
            finished, still = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED if block else concurrent.futures.ALL_COMPLETED)
            for future in finished:
                row = future.result()
                if "error" in row:
                    errors_seen += 1
                    continue
                row["text"] = clean(row["text"], "my", args.digits, None) or ""
                if not calibrating:
                    if not row["text"]:
                        continue
                    row.update(audio=os.path.relpath(os.path.join(args.out, "clips", source, f"{row['key']}.wav"),
                                                     args.out),
                               language="my", source=source, tier=3, synthetic=False, labeler="nara-sar run3-step_6000")
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                audio_seconds += row["seconds"]
                if len(rows) % 200 == 0:
                    handle.flush()
                    wall = time.perf_counter() - started
                    print(f"  {len(rows)} clips  {audio_seconds / 3600:.2f} h  "
                          f"{audio_seconds / max(wall, 1e-9):.1f}x real time", flush=True)
            return still

        for item in items():
            pending.add(pool.submit(_work, item))
            if len(pending) >= args.workers * 4:
                pending = drain(block=True)
        while pending:
            pending = drain(block=False)

    wall = time.perf_counter() - started
    print(f"\nlabelled {len(rows)} clips, {audio_seconds / 3600:.2f} h of audio in {wall / 60:.1f} min "
          f"({audio_seconds / max(wall, 1e-9):.1f}x real time), {errors_seen} skipped")
    if rows:
        conf = np.array([r["confidence"] for r in rows])
        print("confidence percentiles  p10 {:.3f}  p50 {:.3f}  p90 {:.3f}".format(*np.percentile(conf, [10, 50, 90])))
        for t in (0.8, 0.85, 0.9, 0.95):
            kept = sum(r["seconds"] for r in rows if r["confidence"] >= t) / 3600
            print(f"  >= {t}: {kept:.2f} h")
    if calibrating:
        calibration_report(rows)
    print(f"\nwrote {out_jsonl}")


if __name__ == "__main__":
    main()
