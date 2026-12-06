# Evaluation

How well do different approaches find the emotional patterns behind a behavior description? This folder holds the labeled data and the experiment harness.

**Start with the [Level 3 report](REPORT.md)** for the summary of results, limitations and future work.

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
| `llm:hf:<model>` | An open chat model (e.g. `Qwen/Qwen3-4B-Instruct-2507`) reads the description and all 20 definitions, then names the top 3. Runs locally with transformers. |
| `llm:claude:<model>` | The same with Claude through the Anthropic API (default `claude-opus-5-5`); needs `ANTHROPIC_API_KEY`. Structured JSON output, a cached system prompt, and server-side refusal fallback (`fallbacks="default"`, counted in the run's stats). `--llm-effort` sets the effort level (default `medium`). |

For both `llm:` classifiers, `--llm-definitions short` (default) gives the same one-line descriptions as the zero-shot models, and `guide` gives the labeling guide's "use when" and "not to be confused with" rules. A ranking becomes scores 3, 2, 1 for the first three labels and 0 for the rest, so top-1 and top-3 compare directly. ECE, the 70% rule and `--debias` don't apply. Each run's `metrics.json` records `llm_stats`: replies parsed fully or partly, failures, refusals, fallbacks, and tokens used. The evaluation set began as a Claude draft, so compare Claude with a non-Claude model before reading much into its score.

## How results are computed

- Each run scores **every row once**. A decision threshold is tuned on **dev** only (maximizing macro-F1), then applied unchanged to **test**. Choose settings by their dev numbers, and quote test numbers only for the chosen settings.
- **top-1 / top-3 accuracy:** the primary label is the first guess, or among the first three (`none` rows excluded). `top1_any_gold` also counts a first guess that matches an `also_present` label.
- **macro-F1 / micro-F1:** quality of the predicted label *set* against primary + `also_present`, with two rules:
  - **App rule:** keep labels scoring at least 70% of the top, the app's original rule (the app now shows the top 3 after correction instead). It always predicts something, so it can never get a `none` row right.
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

## Label-bias correction (`--debias`)

Zero-shot models score some labels high for almost any text. DeBERTa-v3-base, for example, ranked *Sadness or loss* first for 105 of 139 test rows. `--debias` subtracts each label's usual score before ranking:

```
adjusted[label] = f(score[label]) - average of f(score[label]) over reference texts
```

`f` is the raw score, or its log-odds for the `-logit` modes. The reference texts are either the **dev** texts (`dev-mean`, `dev-mean-logit`), which uses only the texts, never their labels, or **24 everyday sentences** in `data/neutral_texts.txt` (`neutral`, `neutral-logit`). The neutral modes are a form of contextual calibration and need no evaluation data, so their 20 numbers per model could ship with the app.

```bash
python eval/run_eval.py --from-predictions results/<run>/predictions.jsonl --debias dev-mean-logit
```

To update the numbers the app uses: `python eval/compute_label_baselines.py results/<run> --model <model id>` for server models, or open `frontend/tools/label-baselines.html` for the in-browser model (instructions on the page).

Corrected scores aren't probabilities, so the 70% rule and ECE aren't reported for them. Results go to `results/<run>__debias-<mode>/`, together with the `label_baselines.json` that was subtracted. Runs made before this option existed have no `neutral_predictions.jsonl`, so only the dev modes work on them.

## Results so far

From the Colab run of 2026-12-05 (T4 GPU), with the correction applied afterwards to the saved predictions. Each model's correction mode was **chosen on dev**, by top-3 then top-1, and test was then evaluated once. The test split has 139 rows with a primary label.

| Model (labels as the app sends them) | Correction chosen on dev | Test top-1 | Test top-3 | Test macro-F1 (tuned) |
|---|---|---|---|---|
| BART-large-MNLI (backend) | none | 32.4% | 44.6% | 29.0 |
| BART-large-MNLI (backend) | dev-mean-logit | **48.9%** | **74.8%** | 38.1 |
| DeBERTa-v3-large zero-shot | none | 37.4% | 56.1% | 38.3 |
| DeBERTa-v3-large zero-shot | dev-mean | 40.3% | 71.9% | 39.5 |
| DeBERTa-v3-base zero-shot | dev-mean-logit | 36.7% | 64.0% | 35.6 |
| DeBERTa-v3-xsmall (in-browser) | none | 21.6% | 36.7% | 22.0 |
| DeBERTa-v3-xsmall (in-browser) | dev-mean-logit | 24.5% | 51.8% | 24.0 |
| MPNet embeddings (name + description) | dev-mean | 26.6% | 56.1% | 24.6 |
| Floors: overlap / random | none | 8.6% / 7.2% | 18.7% / 15.1% | about 15 |

What holds up under paired bootstrap 95% intervals (10,000 resamples of the test rows):
- **The correction clearly helps BART:** +16.5 top-1 [+7.9, +25.2] and +30.2 top-3 [+20.9, +40.3]. It also clearly helps top-3 for DeBERTa-large (+15.8) and the in-browser model (+15.1). Their top-1 gains (+2.9 each) could be chance.
- **Corrected BART vs corrected DeBERTa-large:** the difference could be chance on both metrics.
- **Corrected BART vs the in-browser model:** BART is clearly better, by +24.5 top-1 and +23.0 top-3. That's the accuracy cost of running free and private in the browser.
- **MPNet vs the in-browser model:** with both corrected, the difference could be chance.
- **Label wording** (emoji or not, name only) and the alternative template made no consistent difference. The alternative template clearly hurt the xsmall model.
- **Hard labels:** in the uncorrected results, *Cognitive distortion* (the catch-all) was never among the first three guesses of BART, DeBERTa-large or the in-browser model, and *Catastrophizing* rarely was (0–14%).
- **Calibration:** raw zero-shot scores are badly calibrated (ECE 0.4–0.8), so the percentages the app shows overstate confidence.

### Neutral-sentence correction (Colab re-run, 2026-12-05)

The second Colab run reproduced every raw result of the first exactly, to four decimals, and added the neutral modes. For each model, the better neutral mode was chosen on dev; test is shown once.

| Model | No correction (test top-1 / top-3) | Neutral correction | Dev-text correction |
|---|---|---|---|
| BART-large-MNLI (backend) | 32.4% / 44.6% | 40.3% / **71.2%** (neutral-logit) | 48.9% / 74.8% |
| DeBERTa-v3-xsmall (in-browser) | 21.6% / 36.7% | 22.3% / **46.8%** (neutral-logit) | 24.5% / 51.8% |
| DeBERTa-v3-large | 37.4% / 56.1% | 41.0% / **69.1%** (neutral) | 40.3% / 71.9% |

- **The neutral correction clearly improves top-3** for all three: BART +26.6 [+17.3, +36.7], the in-browser model +10.1 [+1.4, +18.7], DeBERTa-large +12.9 [+5.0, +20.9]. The top-1 gains could be chance.
- **The dev-text correction is clearly better than the neutral one in only one case,** BART top-1 (+8.6 [+1.4, +15.8]). Part of its edge may come from the dev and test texts sharing one writing style, since both come from the same draft. Real users won't share it, which is one reason the app uses the neutral version.
- **Used in the app:** `neutral-logit` for both app models. BART's baselines come from this Colab run, at full precision as the server runs it. The in-browser model's baselines were measured in the browser with `frontend/tools/label-baselines.html`, because the site runs an 8-bit version. The two agree closely (rank correlation 0.97; mean difference 0.2 log-odds; largest difference *Loneliness*, 1.1).

### Partial correction (tried, not adopted)

The error analysis found that the full correction over-penalizes each model's former favorites. A partial correction subtracts only part of the usual score: `adjusted = f(score) − α × baseline`, with α from 0 (none) to 1 (full). α was chosen on dev from 0, 0.1, …, 1 (best top-3, then top-1, ties to the larger α), and test was then checked once:

| Model | α chosen on dev | Dev top-3 across α | Test top-3: full (α = 1) → tuned |
|---|---|---|---|
| BART (neutral-logit) | 1 | rises steadily, 48% (α = 0) → 77% (α = 1) | 71.2% → 71.2% |
| in-browser (neutral-logit) | 0.9 | flat, 43–47% | 46.8% → 48.9% |
| DeBERTa-large (neutral) | 0.9 | plateau at 83% for α ≥ 0.7 | 69.1% → 69.8% |

The test differences (at most +2.1 points) are within noise, so the app keeps the full correction. A single α can only trade the over-corrected labels against everything else. For the in-browser model, lowering α from 1 to 0.3 brings *Anger defense* back from 0% to 30% top-3, but overall top-3 (dev + test) falls from 46.7% to 41.7%. Fixing the over-correction needs a per-label remedy: a label redesign, better reference sentences, or per-label adjustments, which 60 dev rows are too few to tune reliably.

```bash
python eval/run_eval.py --from-predictions results/<run>/predictions.jsonl --debias neutral-logit --tune-alpha
python eval/run_eval.py --from-predictions results/<run>/predictions.jsonl --debias neutral-logit --alpha 0.5
```

### LLM-prompting baseline (Colab, 2026-12-05)

`Qwen/Qwen3-4B-Instruct-2507` on a T4 GPU, greedy decoding, with each set of definitions. It's a non-Claude model, so its score isn't flattered by the set's Claude-drafted origin. The guide definitions were **chosen on dev** (top-3 83.3% vs 78.3% for the short ones), then test was checked once. All 208 replies parsed with the guide definitions; with the short ones, 2 replies named fewer than three valid labels.

| Model | Dev top-1 / top-3 | Test top-1 | Test top-3 | Test: any gold label in top 3 |
|---|---|---|---|---|
| **Qwen3-4B, guide definitions** | 56.7% / 83.3% | **54.0%** | **75.5%** | 85.6% |
| Qwen3-4B, short definitions | 55.0% / 78.3% | 46.0% | 65.5% | 77.7% |
| BART, neutral-logit (the app's server model) | 46.7% / 76.7% | 40.3% | 71.2% | 83.5% |
| BART, dev-mean-logit | 46.7% / 81.7% | 48.9% | 74.8% | 87.8% |
| DeBERTa-v3-large, neutral | 43.3% / 83.3% | 41.0% | 69.1% | 75.5% |
| DeBERTa-v3-xsmall (in-browser), neutral-logit | 31.7% / 46.7% | 22.3% | 46.8% | 62.6% |

Paired bootstrap on test, Qwen with guide definitions minus each other configuration (95% intervals, 10,000 resamples):

| Compared with | Top-1 | Top-3 |
|---|---|---|
| Qwen3-4B, short definitions | **+7.9** [+0.7, +15.1] | **+10.1** [+3.6, +16.5] |
| BART, neutral-logit | **+13.7** [+2.9, +24.5] | +4.3 [−4.3, +12.9] |
| BART, dev-mean-logit | +5.0 [−5.8, +15.8] | +0.7 [−8.6, +9.4] |
| DeBERTa-v3-large, neutral | **+12.9** [+2.2, +23.7] | +6.5 [−2.9, +15.8] |
| DeBERTa-v3-xsmall (in-browser), neutral-logit | **+31.7** [+20.9, +41.7] | **+28.8** [+18.7, +38.1] |

- **The LLM is clearly better at the first guess** than the corrected zero-shot models the app could use (neutral correction). On top-3, which is what the app shows, its lead over the corrected large zero-shot models could be chance.
- **The definitions matter more than the model.** The same 4B model gains 10 top-3 points from the labeling guide's "use when / not to be confused with" rules. One caveat: the human labelers worked from the same guide, while the zero-shot models only ever see the one-line descriptions.
- **No label-bias correction needed**, but the LLM has favorites of its own: *Fear response* is its first guess 36 times across dev and test, for 10 rows where it's the gold primary.
- **Not used in the app.** It takes about 2.2 s per item on a GPU and doesn't run in the browser. It shows how far prompting can go with better definitions; a Claude run (`llm:claude:`) is still to do.

Per-label results, and how it does on the rows the zero-shot models miss, are in [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md#llm-prompting-baseline).

Caveats: 7 test rows per label (one row moves a per-label number by 14 points); 9 `none` rows in total; dev has only 60 labeled rows, so choosing settings on it is noisy; the set began as a Claude draft (see `LABELING_GUIDE.md`); timings are GPU timings.

## Error analysis

See [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md) for where the models still go wrong after the correction, and why. `error_analysis.py` produces its tables.

## Outputs

`results/` is git-ignored. Each run writes `results/<timestamp>_<spec>/` with `predictions.jsonl` (every score, for the error analysis), `metrics.json`, `per_label_test.csv` and `confusion_test.csv`, and appends one line per split to `results/summary.csv`. To recompute metrics without re-running a model: `python eval/run_eval.py --from-predictions results/<run>/predictions.jsonl`.

## Tests

```bash
cd eval && python -m pytest tests
```

The metric tests use small hand-worked examples. They run in CI on every push.
