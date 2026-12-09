"""Build Whistle fine-tuning data for Burmese from public Hugging Face datasets.

Writes <out>/clips/<source>/*.wav (16 kHz mono PCM16), train/validation/test JSONL, tokens.txt and stats.json.
Validation and test are always real, commercially licensed speech (FLEURS, SLR80); every other source is train-only.

    python examples/burmese/scripts/prepare_data.py --out data/real                        # tier 1: FLEURS + SLR80
    python examples/burmese/scripts/prepare_data.py --out data/mix --synthetic             # + tier 2 synthetic voices
    python examples/burmese/scripts/prepare_data.py --out data/mix --synthetic --myanmartts-hours 30
    python examples/burmese/scripts/prepare_data.py --out data/mix --synthetic \\
        --extra data/voa/pseudo.jsonl --min-confidence 0.9                              # + tier 3 pseudo-labels
    python examples/burmese/scripts/prepare_data.py --out data/all --synthetic --research-only --cap nug=100
    python examples/burmese/scripts/prepare_data.py --out data/smoke --limit 12            # quick check
"""
import argparse
import collections
import hashlib
import io
import json
import os
import re
import tarfile
import unicodedata

import numpy as np
import soundfile as sf

RATE = 16000
BYTES_PER_HOUR = RATE * 4 * 3600  # Whistle keeps every training clip in RAM as float32

# tier 1 real + commercial-friendly, 2 synthetic, 4 research-only (scraped, license claimed by the uploader)
SOURCES = {
    "fleurs": dict(repo="chuuhtetnaing/myanmar-speech-dataset-google-fleurs", text="raw_transcription",
                   splits={"train": "train*", "test": "test"}, tier=1, license="CC-BY-4.0 (Google FLEURS)"),
    "slr80": dict(repo="chuuhtetnaing/myanmar-speech-dataset-openslr-80", text="transcription",
                  splits={"train": "train", "test": "validation"}, tier=1, license="CC-BY-SA-4.0 (Google OpenSLR 80)"),
    "bddc": dict(repo="thantzinphyo/Burmese-Daily-Dialogue-Corpus", text="sentence",
                 splits={"train": "train", "validation": "train", "test": "test_synthetic"}, tier=2,
                 license="CC-BY-4.0 (Burmese Daily Dialogue Corpus)"),
    "datarrx": dict(repo="DatarrX/burmese-synthetic-speech-corpus", text="text", splits={"train": "train"}, tier=2,
                    license="CC-BY-4.0 (DatarrX Burmese Synthetic Speech Corpus)"),
    "datarrx2": dict(repo="DatarrX/burmese-synthetic-speech-dataset", text="text", splits={"train": "train"},
                     tier=2, license="CC-BY-4.0 (DatarrX Burmese Synthetic Speech Dataset)"),
    "myanmartts": dict(repo="freococo/myanmartts_generated_millions_audios", text="text", splits={"train": "train"},
                       tier=2, stream=True, shuffle=True,
                       license="CC0 claimed (MyanmarTTS synthetic; one voice; training data of the generator unclear)"),
    "nug": dict(repo="freococo/nug_myanmar_asr", kind="tar", tier=4,
                license="CC0 claimed by uploader; NUG/FOEIM YouTube education videos"),
    "pvtv": dict(repo="freococo/115hours_pvtv_myanmar_asr", kind="tar", tier=4,
                 license="CC0 claimed by uploader; PVTV YouTube news"),
    "cele": dict(repo="freococo/myanmar_cele_voices", kind="tar", tier=4,
                 license="'other'; Myanmar Celebrity TV TikTok clips"),
    "foeim1": dict(repo="freococo/raw_1hr_myanmar_asr_audio", kind="folder", text="transcript", tier=4,
                   license="MIT claimed by uploader; FOEIM YouTube"),
    "foeim2": dict(repo="freococo/2hr_myanmar_asr_raw_audio", kind="folder", text="transcript", tier=4,
                   license="MIT claimed by uploader; FOEIM YouTube"),
    "foeim3": dict(repo="freococo/3hr_myanmar_asr_raw_audio", kind="folder", text="transcript", tier=4,
                   license="MIT claimed by uploader; FOEIM YouTube"),
    "mig": dict(repo="Ko-Yin-Maung/mig-burmese-audio-transcription", text="transcription",
                splits={"train": "train", "test": "train"}, tier=4, license="none given; YouTube audiobooks"),
    "accent_en": dict(repo="freococo/myanmar-english-accent-speech", kind="tar", tier=4, language="en",
                      license="CC0 claimed by uploader; Burmese-accented English from PVTV/FOEIM"),
}
SYNTHETIC = ("bddc", "datarrx", "datarrx2")
RESEARCH = tuple(name for name, spec in SOURCES.items() if spec["tier"] == 4)

MYANMAR = re.compile(r"[က-႟ꩠ-ꩿꧠ-꧿]")
LATIN = re.compile(r"[A-Za-z]")
INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))
BURMESE_DIGITS = "၀၁၂၃၄၅၆၇၈၉"
TO_BURMESE = str.maketrans("0123456789", BURMESE_DIGITS)
TO_ASCII = str.maketrans(BURMESE_DIGITS, "0123456789")
# A syllable starts at a consonant, independent vowel, digit or sign, unless it is stacked (after ္)
# or killed (followed by ် or ္).
SYLLABLE_START = re.compile(r"(?<!္)([က-အဣ-ဪဿ၀-၏])(?![်္])")


def clean(text, language, digits, zawgyi):
    text = unicodedata.normalize("NFC", (text or "").translate(INVISIBLE))
    text = " ".join(text.replace('"', " ").split())  # FLEURS carries stray CSV quotes; they are never spoken
    if language != "my":
        return text if LATIN.search(text) else None
    if not MYANMAR.search(text):
        return None
    if zawgyi is not None and zawgyi.get_zawgyi_probability(text) > 0.95:
        return None
    if digits == "burmese":
        text = text.translate(TO_BURMESE)
    elif digits == "ascii":
        text = text.translate(TO_ASCII)
    return text


def syllables(text):
    return [s for word in text.split() for s in SYLLABLE_START.sub(r" \1", word).split()]


def decode(data):
    import soxr
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    samples = samples.mean(1)
    if rate != RATE:
        samples = soxr.resample(samples, rate, RATE, quality="HQ")
    peak = float(np.abs(samples).max()) if len(samples) else 0.0
    return samples / peak * 0.95 if peak > 1.0 else samples


def audio_bytes(audio):
    if audio.get("bytes"):
        return audio["bytes"]
    with open(audio["path"], "rb") as handle:
        return handle.read()


def hub_rows(spec, hub_split, limit, seed):
    """(key, audio bytes, text, extra) from a parquet/audiofolder dataset."""
    from datasets import Audio, load_dataset
    data = load_dataset(spec["repo"], split=hub_split, streaming=bool(limit) or spec.get("stream", False))
    data = data.cast_column("audio", Audio(decode=False))
    if spec.get("shuffle") and not limit:
        # shuffles the parquet shard order plus a small row buffer; a big buffer means streaming GBs before row one
        data = data.shuffle(seed=seed, buffer_size=200)
    for k, row in enumerate(data):
        if limit and k >= limit:
            return
        yield row.get("id", k), audio_bytes(row["audio"]), row.get(spec["text"]), row


def list_shards(repo):
    from huggingface_hub import HfFileSystem
    return sorted(p for p in HfFileSystem().find(f"datasets/{repo}") if p.endswith((".tar", ".tar.gz")))


def tar_rows(spec, limit, shards=None):
    """(key, audio bytes, text, extra) from WebDataset shards of <key>.mp3 + <key>.json, streamed over HTTP."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    count = 0
    for shard in shards or list_shards(spec["repo"]):
        pending = {}
        with fs.open(shard, "rb", block_size=8 * 1024 * 1024) as raw, \
                tarfile.open(fileobj=raw, mode="r|gz" if shard.endswith(".gz") else "r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                key, ext = os.path.splitext(os.path.basename(member.name))
                pending.setdefault(key, {})[ext] = archive.extractfile(member).read()
                item = pending[key]
                if ".json" in item and any(e in item for e in (".mp3", ".wav", ".flac")):
                    del pending[key]
                    meta = json.loads(item[".json"])
                    sound = item.get(".mp3") or item.get(".wav") or item.get(".flac")
                    yield f"{os.path.basename(shard).split('.')[0]}_{key}", sound, meta.get("transcript"), meta
                    count += 1
                    if limit and count >= limit:
                        return


def folder_rows(spec, limit):
    """(key, audio bytes, text, extra) from an audiofolder repo: metadata.csv (file_name, transcript) + audio files."""
    import csv
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    root = f"datasets/{spec['repo']}"
    with fs.open(f"{root}/metadata.csv", "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for k, row in enumerate(rows):
        if limit and k >= limit:
            return
        with fs.open(f"{root}/{row['file_name']}", "rb") as audio:
            yield os.path.splitext(os.path.basename(row["file_name"]))[0], audio.read(), row.get(spec["text"]), row


def validation_bucket(key, fraction):
    return int(hashlib.sha1(str(key).encode()).hexdigest(), 16) % 10000 < fraction * 10000


def parse_caps(values):
    caps = {}
    for value in values:
        name, _, hours = value.partition("=")
        if name not in SOURCES or not hours:
            raise SystemExit(f"--cap takes source=hours with a source from {', '.join(SOURCES)}, got {value}")
        caps[name] = float(hours)
    return caps


def read_extra(path, out, min_confidence):
    """Rows of a pseudo-label JSONL, audio rebased onto <out> and filtered by confidence."""
    root = os.path.dirname(os.path.abspath(path))
    kept, dropped = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("confidence", 1.0) < min_confidence or not row.get("text"):
                dropped += 1
                continue
            row["audio"] = os.path.relpath(os.path.join(root, row["audio"]), out)
            row.setdefault("language", "my")
            row.setdefault("synthetic", False)
            row.setdefault("tier", 3)
            kept.append(row)
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/whistle")
    parser.add_argument("--sources", default="fleurs,slr80", help="comma list of: " + ",".join(SOURCES))
    parser.add_argument("--synthetic", action="store_true", help="add tier 2: " + ", ".join(SYNTHETIC))
    parser.add_argument("--myanmartts-hours", type=float, default=0,
                        help="add this many shuffled hours of the 7,633 h MyanmarTTS set (streamed, single voice)")
    parser.add_argument("--research-only", action="store_true",
                        help="add tier 4 scraped sets (" + ", ".join(RESEARCH) + "); NOT for commercial weights")
    parser.add_argument("--extra", action="append", default=[],
                        help="pseudo-label JSONL from pseudo_label.py to merge into train (repeatable)")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="drop --extra rows below this confidence")
    parser.add_argument("--cap", action="append", default=[], metavar="SOURCE=HOURS",
                        help="stop a source after this many training hours (repeatable), e.g. --cap nug=100")
    parser.add_argument("--max-seconds", type=float, default=30.0,
                        help="drop longer clips (Whistle skips clips over 30 s; the token check guards its "
                             "320-token cap)")
    parser.add_argument("--min-seconds", type=float, default=0.5)
    parser.add_argument("--digits", choices=("burmese", "ascii", "keep"), default="burmese",
                        help="one numeral policy for every Burmese source (default: Burmese digits)")
    parser.add_argument("--syllables", type=int, default=0,
                        help="also add the N most frequent training syllables to tokens.txt (try 300-1000)")
    parser.add_argument("--val-fraction", type=float, default=0.05,
                        help="share of FLEURS train sentences held out for validation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="rows per split, streamed (smoke tests)")
    args = parser.parse_args()

    names = [n for n in args.sources.split(",") if n]
    if args.synthetic:
        names += [n for n in SYNTHETIC if n not in names]
    if args.myanmartts_hours and "myanmartts" not in names:
        names.append("myanmartts")
    if args.research_only:
        names += [n for n in RESEARCH if n not in names]
    unknown = set(names) - set(SOURCES)
    if unknown:
        raise SystemExit("unknown sources: " + ", ".join(sorted(unknown)))
    caps = parse_caps(args.cap)
    if args.myanmartts_hours:
        caps["myanmartts"] = args.myanmartts_hours
    if "myanmartts" in names and "myanmartts" not in caps:
        raise SystemExit("myanmartts is 7,633 h / 2.3 TB: give --myanmartts-hours or --cap myanmartts=HOURS")
    if any(SOURCES[n]["tier"] == 4 for n in names):
        print("warning: tier 4 sources are scraped media with licenses claimed by the uploader, and some are "
              "politically sensitive in Myanmar. Use the result for research, not commercial weights.")

    try:
        from myanmartools import ZawgyiDetector
        zawgyi = ZawgyiDetector()
    except ImportError:
        zawgyi = None
        print("warning: myanmartools missing, Zawgyi text is not filtered")

    os.makedirs(args.out, exist_ok=True)
    splits = collections.defaultdict(list)
    stats = collections.defaultdict(collections.Counter)

    for name in names:
        spec = SOURCES[name]
        language = spec.get("language", "my")
        folder = os.path.join(args.out, "clips", name)
        os.makedirs(folder, exist_ok=True)
        cap = caps.get(name, 0) * 3600
        plan = spec.get("splits") or {"train": "train"}
        for hub_split, target in plan.items():
            if spec["tier"] != 1 and target not in ("train", "test_synthetic"):
                target = "train"
            print(f"{name}: {spec['repo']} [{hub_split}] -> {target.rstrip('*')}", flush=True)
            kind = spec.get("kind", "hub")
            source = (tar_rows(spec, args.limit) if kind == "tar" else folder_rows(spec, args.limit) if kind == "folder"
                      else hub_rows(spec, hub_split, args.limit, args.seed))
            s = stats[name]
            for key, sound, raw_text, _ in source:
                if cap and s["train_seconds"] >= cap:
                    break
                text = clean(raw_text, language, args.digits, zawgyi)
                if text is None:
                    s["dropped_text"] += 1
                    continue
                try:
                    samples = decode(sound)
                except Exception as error:  # noqa: BLE001 - count and move on; one bad file should not stop a run
                    s["dropped_audio"] += 1
                    if s["dropped_audio"] <= 5:
                        print(f"  skip {name}/{key}: {error}")
                    continue
                seconds = len(samples) / RATE
                if not args.min_seconds <= seconds <= args.max_seconds:
                    s["dropped_length"] += 1
                    continue
                split = target
                if target == "train*":
                    split = "validation" if validation_bucket(key, args.val_fraction) else "train"
                path = os.path.join(folder, f"{hub_split}_{key}.wav".replace("/", "_"))
                sf.write(path, samples, RATE, subtype="PCM_16")
                splits[split].append({"audio": os.path.relpath(path, args.out), "text": text, "language": language,
                                      "source": name, "tier": spec["tier"], "synthetic": spec["tier"] == 2,
                                      "seconds": round(seconds, 3)})
                s[f"{split}_clips"] += 1
                s[f"{split}_seconds"] += seconds
                if s[f"{split}_clips"] % 5000 == 0:
                    print(f"  {name} {split} {s[f'{split}_clips']} clips "
                          f"{s[f'{split}_seconds'] / 3600:.1f} h", flush=True)

    for path in args.extra:
        rows, dropped = read_extra(path, args.out, args.min_confidence)
        splits["train"] += rows
        s = stats[f"extra:{os.path.basename(path)}"]
        s["train_clips"], s["train_seconds"], s["dropped_confidence"] = (
            len(rows), sum(r["seconds"] for r in rows), dropped)

    # tokens.txt: every Myanmar character in the training text, then the most frequent syllables
    chars = collections.Counter(c for row in splits["train"] for c in row["text"] if MYANMAR.match(c))
    tokens = [c for c, _ in chars.most_common()]
    if args.syllables:
        counts = collections.Counter(s for row in splits["train"] if row["language"] == "my"
                                     for s in syllables(row["text"]) if len(s) > 1 and MYANMAR.match(s))
        tokens += [s for s, _ in counts.most_common(args.syllables)]
    with open(os.path.join(args.out, "tokens.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(tokens) + "\n")

    # Whistle skips transcripts over 320 tokens (bos + language tag + text + eos); drop them here, visibly
    try:
        from cactus.model.whistle_finetune import WhistleTokenizer, token_pieces
        tokenizer = WhistleTokenizer(token_pieces(WhistleTokenizer().sp, tokens))
        too_long = 0
        for split in list(splits):
            kept = [row for row in splits[split] if len(tokenizer.encode(row["text"])) <= 317]
            too_long += len(splits[split]) - len(kept)
            splits[split] = kept
        lengths = [len(tokenizer.encode(row["text"])) for row in splits["train"]]
        token_note = (f"{len(tokenizer.pieces)} new pieces, train transcripts {min(lengths, default=0)}-"
                      f"{max(lengths, default=0)} tokens (cap 317), {too_long} dropped as too long")
    except Exception as error:  # noqa: BLE001 - the tokenizer check is advisory
        token_note = f"token-length check skipped ({error})"

    for split, items in splits.items():
        with open(os.path.join(args.out, f"{split}.jsonl"), "w", encoding="utf-8") as handle:
            for row in items:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def hours(items, keep=lambda r: True):
        return round(sum(r["seconds"] for r in items if keep(r)) / 3600, 2)

    train = splits["train"]
    summary = {
        "splits": {split: {"clips": len(items), "hours": hours(items)} for split, items in sorted(splits.items())},
        "train_hours_by_tier": {f"tier {t}": hours(train, lambda r, t=t: r.get("tier") == t) for t in (1, 2, 3, 4)},
        "train_ram_gb": round(sum(r["seconds"] for r in train) / 3600 * BYTES_PER_HOUR / 1e9, 1),
        "tokens": len(tokens), "token_check": token_note,
        "sources": {name: {**{k: round(v, 1) for k, v in counter.items()},
                           "license": SOURCES.get(name, {}).get("license", "pseudo-labels")}
                    for name, counter in stats.items()},
        "settings": vars(args),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("splits", "train_hours_by_tier", "train_ram_gb", "token_check")},
                     ensure_ascii=False, indent=2))
    print(f"full stats: {os.path.join(args.out, 'stats.json')}")
    if summary["train_ram_gb"] > 25:
        print(f"warning: whistle finetune keeps all training audio in RAM (~{summary['train_ram_gb']} GB here); "
              "cap sources with --cap or train on a machine with more memory")
    missing = {"train", "validation", "test"} - set(splits)
    if missing:
        print("warning: no clips for " + ", ".join(sorted(missing)))


if __name__ == "__main__":
    main()
