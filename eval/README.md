# Evaluation

Planned home for the Level 3 evaluation work:

- `data/labels.csv`: the 20 labels, with a short slug for each and the exact label string sent to the model (built from `shared/labels.json`)
- `data/handlabeled.csv`: hand-labeled behavior descriptions, with a `dev` split for tuning and a held-out `test` split. Written as a Claude draft, then reviewed row by row by a human; see the guide for how and its limitations.
- `data/second_labeler_items.csv`: the 50 rows given to a second labeler, blind, to measure agreement (blind item ID → row ID)
- `LABELING_GUIDE.md`: how to label rows, label definitions and boundaries, and agreement checks
- `data/` will also hold the mapped proxy datasets
- `run_eval.py`: runs any classifier on any dataset and writes a results table
- `results/`: generated predictions and metrics (git-ignored)

See the roadmap in the top-level README.
