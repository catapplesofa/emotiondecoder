"""Write a model's label baselines into shared/label_baselines.json.

The app subtracts each label's baseline (its usual score on everyday, neutral
sentences) before ranking. See eval/emoeval/debias.py and eval/README.md.

    # From a run that saved neutral_predictions.jsonl (any run_eval.py run):
    python eval/compute_label_baselines.py eval/results/<run> --model facebook/bart-large-mnli

The in-browser model must be measured in the browser itself, because the site
runs an 8-bit version of it; use frontend/tools/label-baselines.html and paste
its output into shared/label_baselines.json.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emoeval import debias  # noqa: E402
from emoeval.data import load_labels  # noqa: E402

SHARED = Path(__file__).resolve().parents[1] / "shared" / "label_baselines.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="a results folder containing neutral_predictions.jsonl")
    ap.add_argument("--model", required=True, help="model id the app uses, e.g. facebook/bart-large-mnli")
    ap.add_argument("--space", choices=("logit", "prob"), default="logit")
    ap.add_argument("--note", default="", help="where the numbers came from")
    args = ap.parse_args(argv)

    neutral = [json.loads(l)["scores"] for l in (args.run_dir / "neutral_predictions.jsonl").read_text().splitlines() if l]
    by_slug = debias.baselines(neutral, args.space)
    names = {l.slug: l.name for l in load_labels()}
    data = json.loads(SHARED.read_text()) if SHARED.exists() else {"models": {}}
    data["models"][args.model] = {
        "space": args.space,
        "reference": "eval/data/neutral_texts.txt",
        "n_reference_texts": len(neutral),
        "computed": date.today().isoformat(),
        "note": args.note or f"computed from {args.run_dir.name}",
        "baselines": {names[s]: round(v, 6) for s, v in sorted(by_slug.items(), key=lambda kv: names[kv[0]])},
    }
    write(data)
    print(f"wrote {len(by_slug)} baselines for {args.model} to {SHARED}")


def write(data):
    data["_meta"] = {
        "note": ("Each label's average score on 24 everyday sentences (eval/data/neutral_texts.txt), per model. "
                 "The app ranks labels by f(score) - baseline, where f is the log-odds when space is 'logit'. "
                 "This removes the model's built-in preference for some labels. "
                 "Regenerate with eval/compute_label_baselines.py (server models) or "
                 "frontend/tools/label-baselines.html (in-browser model)."),
    }
    SHARED.write_text(json.dumps({"_meta": data["_meta"], "models": data["models"]}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
