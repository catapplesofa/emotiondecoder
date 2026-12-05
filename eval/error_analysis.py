"""Error-analysis tables for eval/ERROR_ANALYSIS.md.

    python eval/error_analysis.py \\
        "BART=eval/results/<run>:neutral-logit" \\
        "in-browser=eval/results/<run>:neutral-logit" \\
        "DeBERTa-large=eval/results/<run>:neutral"

Each argument is NAME=RUN_DIR[:DEBIAS_MODE]. Prints markdown tables to stdout
and writes the dev rows each model missed to eval/results/dev_misses.csv for
reading by hand.

Test rows are used only in aggregate (per-label rates, confusion counts), never
read one by one, so the test split stays usable for checking future changes
such as a label redesign.
"""

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emoeval import debias  # noqa: E402
from emoeval.data import EVAL_DIR, load_labels, load_rows  # noqa: E402
from emoeval.metrics import ranked  # noqa: E402


def load_model(spec, rows):
    name, _, rest = spec.partition("=")
    run, _, mode = rest.partition(":")
    run = Path(run)
    scores = {json.loads(l)["id"]: json.loads(l)["scores"]
              for l in (run / "predictions.jsonl").read_text().splitlines() if l}
    if mode:
        source, space = debias.parse_mode(mode)
        if source == "dev":
            reference = [scores[r.id] for r in rows if r.split == "dev"]
        else:
            reference = [json.loads(l)["scores"]
                         for l in (run / "neutral_predictions.jsonl").read_text().splitlines() if l]
        base = debias.baselines(reference, space)
        scores = {k: debias.apply(v, base, space) for k, v in scores.items()}
    return name, {k: ranked(v) for k, v in scores.items()}


def pct(x):
    return f"{x * 100:.0f}%"


def main(argv=None):
    specs = argv if argv is not None else sys.argv[1:]
    labels = load_labels()
    names = {l.slug: l.name for l in labels}
    rows = [r for r in load_rows(labels=labels) if not r.is_none]
    models = dict(load_model(s, rows) for s in specs)
    dev = [r for r in rows if r.split == "dev"]
    test = [r for r in rows if r.split == "test"]

    print("## Gold label in the top 3, per label (dev + test, all labeled rows)\n")
    head = "| Label | Rows | " + " | ".join(f"{m} top-3 | {m} median rank" for m in models) + " |"
    print(head)
    print("|" + "---|" * (2 + 2 * len(models)))
    per_label = []
    for l in labels:
        rs = [r for r in rows if r.primary == l.slug]
        cells, avg = [], 0.0
        for m, order in models.items():
            hit = sum(l.slug in order[r.id][:3] for r in rs) / len(rs)
            med = statistics.median(order[r.id].index(l.slug) + 1 for r in rs)
            cells += [pct(hit), f"{med:g}"]
            avg += hit / len(models)
        per_label.append((avg, l.name, len(rs), cells))
    for avg, name, n, cells in sorted(per_label, reverse=True):
        print(f"| {name} | {n} | " + " | ".join(cells) + " |")

    print("\n## Most common confusions: gold primary -> first guess (dev + test)\n")
    for m, order in models.items():
        c = Counter((r.primary, order[r.id][0]) for r in rows if order[r.id][0] != r.primary)
        wrong = sum(c.values())
        partial = sum(order[r.id][0] in r.gold for r in rows if order[r.id][0] != r.primary)
        print(f"**{m}:** {wrong} wrong first guesses out of {len(rows)}; "
              f"{partial} of those ({pct(partial / wrong)}) are an `also_present` label for that row.\n")
        for (g, p), n in c.most_common(6):
            print(f"- {names[g]} -> {names[p]}: {n}")
        print()

    print("## Most over-predicted first guesses (dev + test)\n")
    print("| Model | Label | Times first | Rows where it's the gold primary |")
    print("|---|---|---|---|")
    for m, order in models.items():
        for slug, n in Counter(order[r.id][0] for r in rows).most_common(3):
            print(f"| {m} | {names[slug]} | {n} | {sum(r.primary == slug for r in rows)} |")

    print("\n## Agreement between models (dev + test)\n")
    miss = {m: {r.id for r in rows if r.primary not in o[r.id][:3]} for m, o in models.items()}
    all_miss = set.intersection(*miss.values())
    print(f"Rows where no model has the gold primary in its top 3: {len(all_miss)} of {len(rows)}.")
    by_label = Counter(next(r.primary for r in rows if r.id == i) for i in all_miss)
    print("By gold label: " + ", ".join(f"{names[s]} {n}" for s, n in by_label.most_common()) + "\n")

    out = EVAL_DIR / "results" / "dev_misses.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "gold_primary", "also_present", *[f"{m}_top3" for m in models], "missed_by"])
        for r in dev:
            missed = [m for m, o in models.items() if r.primary not in o[r.id][:3]]
            if missed:
                w.writerow([r.id, r.text, r.primary, "|".join(r.also_present),
                            *["|".join(o[r.id][:3]) for o in models.values()], "|".join(missed)])
    print(f"Dev rows missed by at least one model written to {out.relative_to(EVAL_DIR.parent)} "
          f"({len(dev)} labeled dev rows; test rows deliberately not listed).")


if __name__ == "__main__":
    main()
