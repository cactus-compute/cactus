"""Transcribe a JSONL test set with a built Whistle .cact and report the character error rate (CER).

    python examples/burmese/scripts/evaluate.py data/whistle/test.jsonl --weights out/burmese.cact
    python examples/burmese/scripts/evaluate.py data/whistle/test.jsonl --weights out/burmese.cact --limit 50 --show 5

This is the real-world number: the exported 4-bit model on the native engine with beam search, unlike the quick
greedy score `cactus whistle finetune` prints. Predictions go to <weights>.<test name>.predictions.jsonl.
"""
import argparse
import json
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", help="JSONL with audio, text and language per line")
    parser.add_argument("--weights", required=True, help="tuned .cact from `cactus whistle build`")
    parser.add_argument("--language", default="my")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", type=int, default=3, help="print the N worst clips")
    args = parser.parse_args()

    import cactus
    from cactus.agent.whistle import languages
    from cactus.model.whistle_finetune import errors

    known = languages(args.weights)
    if args.language not in known:
        raise SystemExit(f"{args.weights} knows {', '.join(known)}, not {args.language}")

    root = os.path.dirname(os.path.abspath(args.test))
    with open(args.test, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    whistle = cactus.Whistle(weights=args.weights)
    out = f"{os.path.splitext(args.weights)[0]}.{os.path.splitext(os.path.basename(args.test))[0]}.predictions.jsonl"
    total_edits = total_units = 0
    audio_seconds = wall_seconds = 0.0
    by_source, scored = {}, []
    with open(out, "w", encoding="utf-8") as handle:
        for k, row in enumerate(rows, 1):
            start = time.perf_counter()
            result = whistle.transcribe(os.path.join(root, row["audio"]), language=args.language)
            wall_seconds += time.perf_counter() - start
            audio_seconds += row.get("seconds", 0.0)
            edits, units = errors(row["text"], result["text"], args.language)
            total_edits, total_units = total_edits + edits, total_units + units
            source = by_source.setdefault(row.get("source", "?"), [0, 0])
            source[0], source[1] = source[0] + edits, source[1] + units
            scored.append((edits / max(units, 1), row["text"], result["text"]))
            handle.write(json.dumps({**row, "prediction": result["text"], "edits": edits, "units": units},
                                    ensure_ascii=False) + "\n")
            if k % 50 == 0:
                print(f"  {k}/{len(rows)}  cer {total_edits / max(total_units, 1):.1%}", flush=True)

    print(f"cer        {total_edits / max(total_units, 1):.2%}  ({total_edits}/{total_units} characters, "
          f"{len(rows)} clips)")
    for name, (edits, units) in sorted(by_source.items()):
        print(f"  {name:<9}{edits / max(units, 1):.2%}")
    if audio_seconds:
        print(f"speed      {wall_seconds / audio_seconds:.3f}x real time ({wall_seconds:.1f} s for "
              f"{audio_seconds:.1f} s of audio)")
    for rate, reference, prediction in sorted(scored, reverse=True)[:args.show]:
        print(f"\n  {rate:.0%}\n  ref  {reference}\n  hyp  {prediction}")
    print(f"\npredictions {out}")


if __name__ == "__main__":
    main()
