"""Human review of auto-labels: export a sheet, a Burmese speaker corrects it, import it back as verified data.

    # 1. export (lowest confidence first; opens in Excel, LibreOffice or Google Sheets with Burmese intact)
    python examples/burmese/scripts/review.py export data/mine/pseudo.jsonl --out data/mine/review.csv

    # 2. in the sheet, per row: listen to `audio`, then set `status`
    #      ok     the auto text is right
    #      fix    corrected text written in `corrected_text`
    #      bad    unusable (music, not Burmese, several people talking over each other, cut mid-sentence)
    #    leave status empty for rows you did not review

    # 3. import: reviewed rows become verified data, split by recording so no speaker or session leaks into test
    python examples/burmese/scripts/review.py import data/mine/review.csv --pseudo data/mine/pseudo.jsonl \\
        --test-fraction 0.3

Import writes, next to the pseudo JSONL:
    reviewed_train.jsonl     verified rows for training  -> prepare_data.py --extra (no --min-confidence needed)
    reviewed_test.jsonl      verified rows from held-out recordings -> evaluate.py: your real-world benchmark
    unreviewed.jsonl         the auto-labels nobody looked at, minus the reviewed and bad ones
                             -> prepare_data.py --extra ... --min-confidence X
"""
import argparse
import csv
import hashlib
import json
import os

COLUMNS = ["key", "audio", "seconds", "confidence", "auto_text", "status", "corrected_text", "notes"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(args):
    rows = read_jsonl(args.pseudo)
    rows.sort(key=lambda r: r.get("confidence", 0.0))
    if args.limit:
        rows = rows[:args.limit]
    root = os.path.dirname(os.path.abspath(args.pseudo))
    out_dir = os.path.dirname(os.path.abspath(args.out))
    with open(args.out, "w", encoding="utf-8-sig", newline="") as handle:  # BOM so Excel reads Burmese as UTF-8
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"key": row["key"], "audio": os.path.relpath(os.path.join(root, row["audio"]), out_dir),
                             "seconds": row.get("seconds", ""), "confidence": row.get("confidence", ""),
                             "auto_text": row.get("text", ""), "status": "", "corrected_text": "", "notes": ""})
    hours = sum(r.get("seconds", 0) for r in rows) / 3600
    print(f"wrote {args.out}: {len(rows)} clips, {hours:.2f} h, lowest confidence first")
    print("audio paths are relative to the sheet; keep the sheet beside the clips folder while reviewing")


def import_(args):
    pseudo = read_jsonl(args.pseudo)
    by_key = {row["key"]: row for row in pseudo}
    with open(args.sheet, encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle))
    verified, bad, problems = [], set(), []
    for line, entry in enumerate(sheet, 2):
        status = (entry.get("status") or "").strip().lower()
        key = entry.get("key", "")
        if not status:
            continue
        if key not in by_key:
            problems.append(f"line {line}: key {key} is not in {args.pseudo}")
            continue
        if status == "bad":
            bad.add(key)
            continue
        if status == "ok":
            text = by_key[key]["text"]
        elif status == "fix":
            text = " ".join((entry.get("corrected_text") or "").split())
            if not text:
                problems.append(f"line {line}: status fix but corrected_text is empty")
                continue
        else:
            problems.append(f"line {line}: status must be ok, fix or bad, got {status!r}")
            continue
        row = dict(by_key[key])
        row.update(text=text, auto_text=by_key[key]["text"], reviewed=status, confidence=1.0, tier=1,
                   source=f"{row.get('source', 'mine')}_reviewed")
        verified.append(row)
    for problem in problems[:20]:
        print("  " + problem)

    def held_out(row):
        group = row.get("origin") or row.get("broadcast_date") or row["key"]
        return int(hashlib.sha1(group.encode()).hexdigest(), 16) % 1000 < args.test_fraction * 1000

    test = [r for r in verified if held_out(r)]
    train = [r for r in verified if not held_out(r)]
    reviewed = {r["key"] for r in verified} | bad
    unreviewed = [r for r in pseudo if r["key"] not in reviewed]
    folder = os.path.dirname(os.path.abspath(args.pseudo))
    for name, rows in (("reviewed_train", train), ("reviewed_test", test), ("unreviewed", unreviewed)):
        path = os.path.join(folder, f"{name}.jsonl")
        write_jsonl(path, rows)
        print(f"wrote {path}: {len(rows)} clips, {sum(r.get('seconds', 0) for r in rows) / 3600:.2f} h")

    changed = [r for r in verified if r["reviewed"] == "fix"]
    print(f"\nreviewed {len(verified) + len(bad)}: {len(verified) - len(changed)} ok, {len(changed)} fixed, "
          f"{len(bad)} bad")
    if verified:
        from cactus.model.whistle_finetune import errors
        edits = sum(errors(r["text"], r["auto_text"], "my")[0] for r in verified)
        units = sum(errors(r["text"], r["auto_text"], "my")[1] for r in verified)
        print(f"auto-label CER on the reviewed rows: {edits / max(units, 1):.2%} "
              f"(rows were exported lowest-confidence first, so this overstates the average)")
        if test and not train:
            print("note: every reviewed recording landed in test; lower --test-fraction or review more recordings")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="write a review sheet from a pseudo.jsonl")
    e.add_argument("pseudo")
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=0, help="only the N least confident clips")
    i = sub.add_parser("import", help="turn a reviewed sheet into verified train/test JSONL")
    i.add_argument("sheet")
    i.add_argument("--pseudo", required=True, help="the pseudo.jsonl the sheet was exported from")
    i.add_argument("--test-fraction", type=float, default=0.3,
                   help="share of recordings (not clips) held out as your real-world test set")
    args = parser.parse_args()
    export(args) if args.command == "export" else import_(args)


if __name__ == "__main__":
    main()
