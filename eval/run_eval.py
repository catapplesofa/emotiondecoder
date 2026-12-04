"""Run classifiers on the hand-labeled set and write a results table.

Examples (from the repository root):
    python eval/run_eval.py random overlap
    python eval/run_eval.py zeroshot:facebook/bart-large-mnli
    python eval/run_eval.py zeroshot:facebook/bart-large-mnli --label-format name_desc
    python eval/run_eval.py embedding:sentence-transformers/all-MiniLM-L6-v2
    python eval/run_eval.py --from-predictions eval/results/<run>/predictions.jsonl

Each run scores every row once (dev and test). The decision threshold is tuned
on dev only and then applied unchanged to test. Report test numbers; use dev
for choosing settings.

Outputs in eval/results/<run>/: predictions.jsonl (all scores), metrics.json,
per_label_test.csv, confusion_test.csv. One line per split is also appended to
eval/results/summary.csv.
"""

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emoeval import classifiers  # noqa: E402
from emoeval.data import EVAL_DIR, load_labels, load_rows  # noqa: E402
from emoeval.metrics import confusion, evaluate_split, tune_threshold  # noqa: E402

SUMMARY_FIELDS = [
    "run", "classifier", "split", "n_rows", "top1_accuracy", "top3_accuracy", "top1_any_gold",
    "macro_f1_app_rule", "macro_f1_tuned", "micro_f1_tuned", "none_accuracy_tuned",
    "mean_labels_tuned", "threshold", "ece", "ms_per_item",
]


def score_rows(clf, rows, batch_size=16):
    scores, started = {}, time.perf_counter()
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        for row, s in zip(batch, clf.score([r.text for r in batch])):
            scores[row.id] = s
        print(f"  scored {min(i + batch_size, len(rows))}/{len(rows)}", end="\r", flush=True)
    print()
    return scores, (time.perf_counter() - started) * 1000 / len(rows)


def _r(x):
    return "" if x is None else round(x, 4)


def write_outputs(run_dir, name, rows, labels, scores, ms_per_item):
    slugs = [l.slug for l in labels]
    dev = [r for r in rows if r.split == "dev"]
    test = [r for r in rows if r.split == "test"]
    threshold = tune_threshold(dev, scores, slugs)
    results = {s: evaluate_split(rs, scores, slugs, threshold) for s, rs in (("dev", dev), ("test", test))}
    meta = {"run": run_dir.name, "classifier": name, "ms_per_item": ms_per_item,
            "threshold_tuned_on": "dev", "n_dev": len(dev), "n_test": len(test)}
    (run_dir / "metrics.json").write_text(json.dumps({**meta, **results}, indent=2))

    with open(run_dir / "per_label_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "support", "predicted", "precision", "recall", "f1"])
        for s, m in results["test"]["threshold_rule"]["per_label"].items():
            w.writerow([s, m["support"], m["predicted"], _r(m["precision"]), _r(m["recall"]), _r(m["f1"])])
    with open(run_dir / "confusion_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold_primary", "predicted_top1", "count"])
        for (g, p), n in sorted(confusion(test, scores).items(), key=lambda kv: -kv[1]):
            w.writerow([g, p, n])

    summary = EVAL_DIR / "results" / "summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        for split, m in results.items():
            w.writerow({
                "run": run_dir.name, "classifier": name, "split": split, "n_rows": m["n_rows"],
                "top1_accuracy": _r(m["top1_accuracy"]), "top3_accuracy": _r(m["top3_accuracy"]),
                "top1_any_gold": _r(m["top1_any_gold"]),
                "macro_f1_app_rule": _r(m["app_rule"]["macro_f1"]),
                "macro_f1_tuned": _r(m["threshold_rule"]["macro_f1"]),
                "micro_f1_tuned": _r(m["threshold_rule"]["micro_f1"]),
                "none_accuracy_tuned": _r(m["threshold_rule"]["none_accuracy"]),
                "mean_labels_tuned": _r(m["threshold_rule"]["mean_labels_predicted"]),
                "threshold": _r(threshold), "ece": _r(m["ece"]), "ms_per_item": _r(ms_per_item),
            })
    return results, threshold


def print_table(name, results, threshold, ms):
    t = results["test"]
    pct = lambda x: "  n/a" if x is None else f"{x * 100:5.1f}"  # noqa: E731
    print(f"\n{name}")
    print(f"  test ({t['n_rows']} rows): top-1 {pct(t['top1_accuracy'])}%  top-3 {pct(t['top3_accuracy'])}%  "
          f"macro-F1 app rule {pct(t['app_rule']['macro_f1'])}  tuned {pct(t['threshold_rule']['macro_f1'])} "
          f"(threshold {threshold:.3f} from dev)  'none' correct {pct(t['threshold_rule']['none_accuracy'])}%  "
          f"{ms:.0f} ms/item")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="*", help="classifier specs, e.g. random overlap zeroshot:facebook/bart-large-mnli")
    ap.add_argument("--label-format", choices=classifiers.LABEL_FORMATS,
                    help="how labels are written for the model (default: app for zeroshot, name_desc for embedding)")
    ap.add_argument("--template", help='zero-shot hypothesis template (default "This example is {}.")')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-predictions", type=Path, help="recompute metrics from a saved predictions.jsonl")
    args = ap.parse_args(argv)
    if not args.specs and not args.from_predictions:
        ap.error("give at least one classifier spec, or --from-predictions")

    labels = load_labels()
    rows = load_rows(labels=labels)
    (EVAL_DIR / "results").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    if args.from_predictions:
        records = [json.loads(line) for line in args.from_predictions.read_text().splitlines() if line]
        scores = {r["id"]: r["scores"] for r in records}
        meta = json.loads((args.from_predictions.parent / "metrics.json").read_text())
        run_dir = args.from_predictions.parent
        results, threshold = write_outputs(run_dir, meta["classifier"], rows, labels, scores, meta["ms_per_item"])
        print_table(meta["classifier"], results, threshold, meta["ms_per_item"])
        return

    for spec in args.specs:
        clf = classifiers.build(spec, labels, args.label_format, args.template, args.seed)
        print(f"Running {clf.name} on {len(rows)} rows")
        scores, ms = score_rows(clf, rows)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", spec)[:60]
        run_dir = EVAL_DIR / "results" / f"{stamp}_{safe}"
        if args.label_format:
            run_dir = run_dir.with_name(run_dir.name + f"_{args.label_format}")
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "predictions.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps({"id": row.id, "split": row.split, "scores": scores[row.id]}) + "\n")
        results, threshold = write_outputs(run_dir, clf.name, rows, labels, scores, ms)
        print_table(clf.name, results, threshold, ms)
        print(f"  saved to {run_dir.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
