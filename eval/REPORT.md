# Level 3 report: how well does Emotion Decoder work, and why?

Written 2026-12-06. This is the summary of the Level 3 work. The details are in [`README.md`](README.md) (setup and full results), [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md) (where and why models fail) and [`LABELING_GUIDE.md`](LABELING_GUIDE.md) (how the data was labeled).

## The question

Emotion Decoder takes a sentence about something a person did and suggests which of 20 emotional patterns may be driving it. No dataset or model existed for this task, so the original prototype used a zero-shot model (BART-large-MNLI) and was never measured. Level 3 set out to answer three questions:

1. How accurate is the app, and is the small model the public site runs in the browser good enough?
2. Can accuracy be improved cheaply, without training a model?
3. Where does it still go wrong, and what would fix it?

## What was built

- **An evaluation set:** 208 behavior descriptions, each with a primary label and up to two secondary labels, split into dev (62 rows) and test (146 rows, 139 with a primary label). Each of the 20 labels is the primary label for about 10 rows, plus 9 `none` rows with no emotional driver.
- **A labeling guide** with a "use when / not to be confused with" rule for every label.
- **An experiment harness** (`run_eval.py`) that runs any classifier on both splits with the same metrics: random and word-overlap floors, four zero-shot models, two embedding models, and LLM prompting (an open model and Claude). It runs free in a Colab notebook.
- **Rules for honest results:** every setting (threshold, correction mode, definitions) was chosen on dev, and test was evaluated once for the chosen setting. Differences were checked with paired bootstrap 95% intervals. In the error analysis, test rows were used only in aggregate, never read one by one.

## Main results

Test set, 139 rows with a primary label. "Top-3" means the gold primary label is among the three patterns the app shows. Times are per description on a Colab T4 GPU.

| Configuration | Top-1 | Top-3 | Macro-F1 (tuned) | Time per item | Size |
|---|---|---|---|---|---|
| Floors: random / word overlap | 7.2% / 8.6% | 15.1% / 18.7% | about 15 | — | — |
| BART-large-MNLI, as the prototype used it | 32.4% | 44.6% | 29.0 | 0.22 s | 1.6 GB |
| **BART-large-MNLI + neutral correction** (the app's server model) | 40.3% | **71.2%** | 36.3 | 0.22 s | 1.6 GB |
| DeBERTa-v3-xsmall, uncorrected | 21.6% | 36.7% | 22.0 | 0.09 s | 96 MB at 8-bit |
| **DeBERTa-v3-xsmall + neutral correction** (the public site, in the browser) | 22.3% | **46.8%** | 22.5 | 0.09 s | 96 MB at 8-bit |
| DeBERTa-v3-large + neutral correction (reference) | 41.0% | 69.1% | 38.9 | 0.15 s | about 1.7 GB |
| Qwen3-4B prompted with the labeling guide (reference) | **54.0%** | **75.5%** | 47.3 | 2.2 s | about 8 GB |

### 1. The prototype was much less accurate than it looked, and a simple correction fixed most of it

Zero-shot models give some labels a high score for almost any text. BART rated *Avoidance coping* highly even for "I bought groceries on the way home." The fix is to subtract each label's usual score, measured once on 24 everyday neutral sentences. It needs no labeled data and adds no running cost, so it shipped in the app.

- BART's top-3 accuracy rose from **44.6% to 71.2%** (+26.6 points, interval [+17.3, +36.7]).
- The correction clearly improved top-3 for every model tested.
- The app now shows a ranked top 3 without percentages, because raw scores were badly overconfident (calibration error 0.44–0.65 for the app's models) and corrected scores aren't probabilities.

### 2. The free in-browser model costs a lot of accuracy

With both corrected, BART beats the in-browser model by about 24 points on top-3 (71.2% vs 46.8%). The public site runs the small model because hosting BART needs about 3 GB of memory around the clock, and free hosting no longer covers that. That's a cost decision, not an accuracy one, and it's the biggest gap between what the project can do and what the public site shows.

### 3. Where the models fail is mostly about the labels, not the models

The error analysis read every dev miss by hand:
- **Many misses aren't plain mistakes.** Of BART's 14 dev misses, only 1 is clearly wrong. The rest are partly right (a secondary gold label is in the top 3), debatable, or the catch-all label.
- ***Cognitive distortion* can't work as written.** It's defined by exclusion ("a distortion not covered by the other three"), which a zero-shot model can't apply. It's in the top 3 only 10–20% of the time.
- **The correction over-corrects each model's former favorites.** For example, the in-browser model's *Anger defense* fell from 70% to 0% top-3. A partial correction was tried and didn't help, so this needs a per-label fix.
- **Models label the visible reaction, not the hidden driver.** "I ghosted the recruiter right after they told me I was their top candidate" is labeled *Withdrawal*, not *Self-sabotage*.

### 4. Better definitions help more than a bigger model

A 4B open LLM, prompted with all 20 labels, is clearly better at the first guess (+13.7 top-1 over corrected BART). Its top-3 lead could be chance. The same LLM with the one-line descriptions the zero-shot models get is 10 points worse on top-3 than with the labeling guide's rules. So the biggest available gain is in how the labels are described. Even the LLM still labels the reaction rather than the driver in the clearest examples.

## Limitations

- **Small data.** About 10 rows per label (7 in test), so one row moves a per-label number by 10–14 points. Only large differences between models are reliable, and per-label results are rough. The 60 dev rows make choosing settings noisy.
- **The data began as an LLM draft.** Claude wrote and first labeled all 208 rows, and a human then reviewed every row. The text may be more stereotypical than what real users type, and it may favor LLM-based methods. For that reason the LLM baseline used a non-Claude model.
- **Agreement is unmeasured.** The reviewer kept Claude's primary label on 207 of 208 rows, which may partly reflect anchoring on the pre-selected draft. A blind second labeling of 50 rows is set up (`data/second_labeler_items.csv`) but hasn't been done, so there's no inter-annotator agreement figure yet.
- **Single primary label.** Many behaviors genuinely have more than one driver. The lenient "any gold label in the top 3" metric is reported alongside, but the main metric counts only the primary label.
- **Shipped and measured models differ slightly.** The site runs an 8-bit in-browser model; the evaluation used the full-precision version. Their label baselines agree closely, but accuracy wasn't measured in the browser.
- **Not a clinical tool.** Accuracy here means agreement with the project's own labels, not clinical validity. The labels and suggestions haven't been reviewed by a mental-health professional, and the crisis check is a keyword list.

## Future work

In rough order of expected value:

1. **Redesign the label set.** Replace *Cognitive distortion* with the specific distortions it stands for (personalization, emotional reasoning, discounting the positive), and rewrite descriptions in terms of behavior and motive. Measure on dev, then check test once. The LLM result suggests this is where most of the remaining gain is.
2. **Grow and diversify the data.** Add human-written rows from real situations, and complete the blind second labeling to measure agreement.
3. **Host BART** on paid or sponsored hardware, as an option on the public site or a fallback when the browser model can't load. Everything for this is ready; it costs about $22 a month.
4. **Try a Claude run** of the LLM baseline (`llm:claude:`, already in the harness) and compare it with Qwen.
5. **Fix the over-correction per label**, for example with better reference sentences, once there's more dev data to tune on.
6. **Expert review** of the labels, suggestions and crisis check by a qualified mental-health professional, and a model-based crisis check alongside the keyword list.
7. **Fine-tuning** a small model becomes worthwhile only with much more labeled data. With about 200 rows it would mostly learn the draft's writing style.

## Reproduce

Open [`notebooks/level3_experiments.ipynb`](../notebooks/level3_experiments.ipynb) in Colab and run all cells (free T4 GPU, under an hour without the optional Claude run). It writes every run's predictions and metrics to `eval/results/`. The tables in `README.md` and `ERROR_ANALYSIS.md` come from the 2026-12-05 runs; the second run reproduced the first exactly.
