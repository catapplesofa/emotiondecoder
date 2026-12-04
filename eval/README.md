# Evaluation

How well do different approaches find the emotional patterns behind a behavior description? This folder holds the labeled data and the experiment harness.

## Data

- `data/labels.csv`: the 20 labels, with a short slug for each and the exact label string sent to the model (built from `shared/labels.json`)
- `data/handlabeled.csv`: 208 hand-labeled behavior descriptions: a primary label, up to two `also_present` labels, and a `dev` (62) or `test` (146) split. Written as a Claude draft, then reviewed row by row by a human; see the guide for how and its limitations.
- `data/second_labeler_items.csv`: the 50 rows given to a second labeler, blind, to measure agreement (blind item ID → row ID)
- `LABELING_GUIDE.md`: how to label rows, label definitions and boundaries, and agreement checks

## Running experiments

The easy way is the Colab notebook, [`notebooks/level3_experiments.ipynb`](../notebooks/level3_experiments.ipynb). It runs everything on Google's machines (free GPU) and installs nothing on your computer. Open it in Colab: https://colab.research.google.com/github/catapplesofa/emotiondecoder/blob/main/notebooks/level3_experiments.ipynb

Or from the repository root, on any machine:

```bash
python eval/run_eval.py random overlap                       # floors: no extra installs needed
pip install -r eval/requirements.txt                          # plus torch, for the models below
python eval/run_eval.py zeroshot:facebook/bart-large-mnli
python eval/run_eval.py --label-format name_desc zeroshot:MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33
python eval/run_eval.py embedding:sentence-transformers/all-MiniLM-L6-v2
```

| Classifier spec | What it is |
|---|---|
| `random` | Random scores, seeded. The floor. |
| `overlap` | Words shared with each label's name and description. No machine learning; built only from the label definitions. |
| `zeroshot:<model>` | NLI zero-shot classification, each label scored independently, as in the app. Options: `--label-format app` (emoji + name + description, the default), `name_desc` or `name`, and `--template`. |
| `embedding:<model>` | Cosine similarity between sentence embeddings of the text and each label (`name_desc` by default). |

## How results are computed

- Each run scores **every row once**. A decision threshold is tuned on **dev** only (maximizing macro-F1), then applied unchanged to **test**. Choose settings by their dev numbers, and quote test numbers only for the chosen settings.
- **top-1 / top-3 accuracy:** the primary label is the first guess, or among the first three (`none` rows excluded). `top1_any_gold` also counts a first guess that matches an `also_present` label.
- **macro-F1 / micro-F1:** quality of the predicted label *set* against primary + `also_present`, with two rules:
  - **App rule:** keep labels scoring at least 70% of the top, as the app does. It always predicts something, so it can never get a `none` row right.
  - **Tuned threshold:** keep labels scoring at or above the dev-tuned threshold.
- **`none_accuracy`:** on the 9 `none` rows, the share where nothing was predicted.
- **ECE (expected calibration error):** the gap between the top score and actual top-1 accuracy. It's meaningful for zero-shot probabilities only, not embedding similarities.
- **`ms_per_item`:** average time per description on the machine that ran it. Compare only within one machine.

**The floor to beat:** with the floors, the dev-tuned threshold ends up predicting all 20 labels for every row, which already scores about 15 macro-F1 on test. Always read macro-F1 together with `mean_labels_tuned`.

Floors measured on test:

| | Top-1 | Top-3 | Macro-F1 (tuned) |
|---|---|---|---|
| `random` | 7.2% | 15.1% | 14.9 |
| `overlap` | 8.6% | 18.7% | 15.3 |

Keyword-style overlap barely beats random, so the set can't be solved by spotting label words.

## Outputs

`results/` is git-ignored. Each run writes `results/<timestamp>_<spec>/` with `predictions.jsonl` (every score, for the error analysis), `metrics.json`, `per_label_test.csv` and `confusion_test.csv`, and appends one line per split to `results/summary.csv`. To recompute metrics without re-running a model: `python eval/run_eval.py --from-predictions results/<run>/predictions.jsonl`.

## Tests

```bash
cd eval && python -m pytest tests
```

The metric tests use small hand-worked examples. They run in CI on every push.
