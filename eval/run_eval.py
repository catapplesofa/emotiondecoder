"""Run classifiers on the hand-labeled set and write a results table.

Examples (from the repository root):
    python eval/run_eval.py random overlap
    python eval/run_eval.py zeroshot:facebook/bart-large-mnli
    python eval/run_eval.py zeroshot:facebook/bart-large-mnli --label-format name_desc
    python eval/run_eval.py embedding:sentence-transformers/all-MiniLM-L6-v2
    python eval/run_eval.py llm:hf:Qwen/Qwen3-4B-Instruct-2507
    python eval/run_eval.py llm:claude:claude-opus-5-5 --llm-definitions guide     # needs ANTHROPIC_API_KEY
    python eval/run_eval.py --from-predictions eval/results/<run>/predictions.jsonl
    python eval/run_eval.py --from-predictions eval/results/<run>/predictions.jsonl --debias dev-mean-logit
    python eval/run_eval.py --from-predictions eval/results/<run>/predictions.jsonl --debias neutral-logit --tune-alpha

Each run scores every row once (dev and test). The decision threshold is tuned
on dev only and then applied unchanged to test. Report test numbers; use dev
for choosing settings.

Outputs in eval/results/<run>/: predictions.jsonl (all scores),
neutral_predictions.jsonl (scores for eval/data/neutral_texts.txt, used by the
--debias neutral modes), metrics.json, per_label_test.csv, confusion_test.csv.
One line per split is also appended to eval/results/summary.csv.

--debias subtracts each label's usual score before ranking (see
emoeval/debias.py). Its results go to a sibling folder <run>__debias-<mode>.
--alpha subtracts only part of the usual score; --tune-alpha picks alpha from
0, 0.1, ..., 1 by dev top-3 accuracy (then top-1; ties go to the larger alpha).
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

from emoeval import classifiers, debias  # noqa: E402
from emoeval.data import EVAL_DIR, load_labels, load_rows  # noqa: E402
from emoeval.metrics import confusion, evaluate_split, ranking_metrics, tune_threshold  # noqa: E402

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


def debiased(mode, rows, scores, neutral_scores, alpha=1.0):
    """Apply label-bias correction; returns the adjusted scores and the baselines used."""
    source, space = debias.parse_mode(mode)
    if source == "dev":
        reference = [scores[r.id] for r in rows if r.split == "dev"]
    else:
        if not neutral_scores:
            raise SystemExit(f"--debias {mode} needs neutral_predictions.jsonl; re-run the model with this "
                             "version of run_eval.py (older runs only support the dev-mean modes)")
        reference = neutral_scores
    base = debias.baselines(reference, space)
    return {rid: debias.apply(s, base, space, alpha) for rid, s in scores.items()}, base


def tune_alpha(mode, rows, scores, neutral_scores):
    """Pick alpha on dev only: best top-3, then top-1, then the larger alpha."""
    dev = [r for r in rows if r.split == "dev"]
    grid = []
    for a in debias.ALPHA_GRID:
        adjusted, _ = debiased(mode, rows, scores, neutral_scores, a)
        m = ranking_metrics(dev, adjusted)
        grid.append({"alpha": a, "dev_top1": m["top1_accuracy"], "dev_top3": m["top3_accuracy"]})
    best = max(grid, key=lambda g: (round(g["dev_top3"], 9), round(g["dev_top1"], 9), g["alpha"]))
    return best["alpha"], grid


def write_outputs(run_dir, name, rows, labels, scores, ms_per_item, probabilistic=True, extra_meta=None):
    slugs = [l.slug for l in labels]
    dev = [r for r in rows if r.split == "dev"]
    test = [r for r in rows if r.split == "test"]
    threshold = tune_threshold(dev, scores, slugs)
    results = {s: evaluate_split(rs, scores, slugs, threshold, probabilistic)
               for s, rs in (("dev", dev), ("test", test))}
    meta = {"run": run_dir.name, "classifier": name, "ms_per_item": ms_per_item, "probabilistic": probabilistic,
            "threshold_tuned_on": "dev", "n_dev": len(dev), "n_test": len(test), **(extra_meta or {})}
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
                "macro_f1_app_rule": _r(m["app_rule"]["macro_f1"]) if m["app_rule"] else "",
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
    app = t["app_rule"]["macro_f1"] if t["app_rule"] else None
    print(f"  test ({t['n_rows']} rows): top-1 {pct(t['top1_accuracy'])}%  top-3 {pct(t['top3_accuracy'])}%  "
          f"macro-F1 app rule {pct(app)}  tuned {pct(t['threshold_rule']['macro_f1'])} "
          f"(threshold {threshold:.3f} from dev)  'none' correct {pct(t['threshold_rule']['none_accuracy'])}%  "
          f"{ms:.0f} ms/item")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="*", help="classifier specs, e.g. random overlap zeroshot:facebook/bart-large-mnli")
    ap.add_argument("--label-format", choices=classifiers.LABEL_FORMATS,
                    help="how labels are written for the model (default: app for zeroshot, name_desc for embedding)")
    ap.add_argument("--template", help='zero-shot hypothesis template (default "This example is {}.")')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-definitions", choices=("short", "guide"), default="short",
                    help="llm classifiers: one-line label descriptions, or the labeling guide's definitions")
    ap.add_argument("--llm-effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium",
                    help="llm:claude classifiers: effort level (default medium)")
    ap.add_argument("--from-predictions", type=Path, help="recompute metrics from a saved predictions.jsonl")
    ap.add_argument("--debias", choices=debias.MODES,
                    help="subtract each label's usual score before ranking (estimated on dev texts or neutral texts)")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="with --debias: fraction of the usual score to subtract, 0..1 (default 1 = full)")
    ap.add_argument("--tune-alpha", action="store_true",
                    help="with --debias: choose alpha from 0, 0.1, ..., 1 on dev, then report test once")
    args = ap.parse_args(argv)
    if not args.specs and not args.from_predictions:
        ap.error("give at least one classifier spec, or --from-predictions")
    if (args.tune_alpha or args.alpha != 1.0) and not args.debias:
        ap.error("--alpha and --tune-alpha need --debias")
    if not 0.0 <= args.alpha <= 1.0:
        ap.error("--alpha must be between 0 and 1")

    labels = load_labels()
    rows = load_rows(labels=labels)
    (EVAL_DIR / "results").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    if args.from_predictions:
        run_dir = args.from_predictions.parent
        records = [json.loads(line) for line in args.from_predictions.read_text().splitlines() if line]
        scores = {r["id"]: r["scores"] for r in records}
        neutral_file = run_dir / "neutral_predictions.jsonl"
        neutral = ([json.loads(l)["scores"] for l in neutral_file.read_text().splitlines() if l]
                   if neutral_file.exists() else None)
        meta = json.loads((run_dir / "metrics.json").read_text())
        name = meta["classifier"].split(" +debias")[0]
        probabilistic = meta.get("probabilistic", True)
        if args.debias and not probabilistic:
            raise SystemExit("--debias doesn't apply to this run: its scores are a ranking, not probabilities")
        report(run_dir, name, rows, labels, scores, neutral, meta["ms_per_item"], args.debias,
               args.alpha, args.tune_alpha, probabilistic=probabilistic, stats=meta.get("llm_stats"))
        return

    for spec in args.specs:
        clf = classifiers.build(spec, labels, args.label_format, args.template, args.seed,
                                args.llm_definitions, args.llm_effort)
        probabilistic = getattr(clf, "probabilistic", True)
        if args.debias and not probabilistic:
            raise SystemExit(f"--debias doesn't apply to {spec}: its scores are a ranking, not probabilities")
        print(f"Running {clf.name} on {len(rows)} rows")
        scores, ms = score_rows(clf, rows)
        # Neutral sentences are only used by --debias, which needs probability-like scores.
        neutral = clf.score(debias.load_neutral_texts()) if probabilistic else None
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", spec)[:60]
        run_dir = EVAL_DIR / "results" / f"{stamp}_{safe}"
        if args.label_format:
            run_dir = run_dir.with_name(run_dir.name + f"_{args.label_format}")
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "predictions.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps({"id": row.id, "split": row.split, "scores": scores[row.id]}) + "\n")
        if neutral is not None:
            with open(run_dir / "neutral_predictions.jsonl", "w") as f:
                for text, s in zip(debias.load_neutral_texts(), neutral):
                    f.write(json.dumps({"text": text, "scores": s}) + "\n")
        stats = getattr(clf, "stats", None)
        report(run_dir, clf.name, rows, labels, scores, neutral, ms, None, probabilistic=probabilistic, stats=stats)
        if stats:
            print("  " + ", ".join(f"{k}: {v}" for k, v in stats.items()))
        if args.debias:
            report(run_dir, clf.name, rows, labels, scores, neutral, ms, args.debias, args.alpha, args.tune_alpha)


def report(run_dir, name, rows, labels, scores, neutral, ms, mode, alpha=1.0, tune=False,
           probabilistic=True, stats=None):
    """Write metrics for raw scores (mode None) or bias-corrected scores."""
    if mode is None:
        results, threshold = write_outputs(run_dir, name, rows, labels, scores, ms, probabilistic=probabilistic,
                                           extra_meta={"llm_stats": stats} if stats else None)
    else:
        grid = None
        if tune:
            alpha, grid = tune_alpha(mode, rows, scores, neutral)
        adjusted, base = debiased(mode, rows, scores, neutral, alpha)
        suffix = "" if alpha == 1.0 and not tune else f", alpha={alpha:g}" + (" tuned on dev" if tune else "")
        name = f"{name} +debias({mode}{suffix})"
        dir_suffix = "" if alpha == 1.0 and not tune else f"-a{alpha:.1f}" + ("-tuned" if tune else "")
        run_dir = run_dir.with_name(f"{run_dir.name}__debias-{mode}{dir_suffix}")
        run_dir.mkdir(exist_ok=True)
        (run_dir / "label_baselines.json").write_text(json.dumps(base, indent=2))
        if grid:
            (run_dir / "alpha_tuning.json").write_text(json.dumps(grid, indent=2))
            print(f"  alpha chosen on dev: {alpha:g}  (" + ", ".join(
                f"{g['alpha']:g}: top-3 {g['dev_top3'] * 100:.0f}%" for g in grid) + ")")
        results, threshold = write_outputs(run_dir, name, rows, labels, adjusted, ms, probabilistic=False,
                                           extra_meta={"debias": mode, "alpha": alpha, "alpha_tuned_on_dev": tune})
    print_table(name, results, threshold, ms)
    print(f"  saved to {run_dir}")


if __name__ == "__main__":
    main()
