# Error analysis

Where the models still go wrong after the label-bias correction, and why. Written 2026-12-05 from the second Colab run of the same day.

## What was analyzed

The configurations the app ships, plus the strongest model as a reference:

| Name here | Model | Correction |
|---|---|---|
| **BART** | `facebook/bart-large-mnli` (server) | `neutral-logit` |
| **in-browser** | `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | `neutral-logit` |
| **DeBERTa-large** | `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` (reference) | `neutral` |

The in-browser numbers come from the full-precision model in Colab. The site runs an 8-bit version, whose label baselines differ slightly (see `eval/README.md`).

**How the two splits were used.** Individual rows were read only from the **dev** split (60 labeled rows). The test split was used only in aggregate: per-label rates and confusion counts. No test row was read individually, so the test set stays usable for checking changes this analysis recommends, such as a label redesign.

A "miss" below means the gold primary label is not in the model's top 3, which is what the app shows.

## Summary

1. **Most misses for the stronger models aren't plain mistakes.** Of BART's 14 dev misses, only 1 is clearly wrong. Most are partly right (a secondary gold label is in the top 3), the hard *Cognitive distortion* label, or debatable gold labels. DeBERTa-large has 2 clear errors out of 10. The in-browser model has 8 out of 32.
2. ***Cognitive distortion* is a label-design problem, not just a model problem.** It's a catch-all defined by exclusion, which a zero-shot model can't apply. It's in the top 3 only 10–20% of the time, and it accounts for 7 of the 21 rows that no model gets.
3. **The correction over-penalizes each model's former favorites.** The same correction that fixed most labels pushed down the labels each model used to over-predict. The in-browser model's *Anger defense* fell from 70% to 0% top-3, which explains most of its clear errors.
4. **Models label the visible reaction rather than the hidden driver.** For *"I ghosted the recruiter right after they told me I was their top candidate,"* all three models answer *Withdrawal* or *Shame*. The gold label, *Self-sabotage*, requires inferring a motive from the timing.
5. **The correction fixed *Catastrophizing* for the large models** (BART from 10% to 80% top-3, DeBERTa-large from 20% to 70%), but not for the in-browser model (10% before and after).
6. **An LLM given the labeling guide recovers about half of the hardest rows,** but not the reaction-vs-driver cases. See [LLM-prompting baseline](#llm-prompting-baseline).

## Miss categories (dev split)

Each miss (row × model) was given one category, in this order of precedence. The categories were assigned by Claude during the analysis and should be spot-checked by the author.

| Category | Meaning | BART | in-browser | DeBERTa-large |
|---|---|---|---|---|
| **Partly right** | The top 3 includes a secondary (`also_present`) gold label | 5 | 9 | 3 |
| **Catch-all label** | Gold is *Cognitive distortion* | 3 | 3 | 3 |
| **Debatable gold** | The model's answer is a defensible primary label | 3 | 5 | 1 |
| **Neighboring label** | Confuses a pair the labeling guide warns about (e.g. avoidance vs self-sabotage, fear vs catastrophizing, control-seeking vs perfectionism) | 1 | 4 | 1 |
| **Reaction, not driver** | Picks the visible reaction (withdrawal, shame) over the underlying driver | 1 | 2 | 0 |
| **Literal-activity trap** | Matches the activity words rather than the motive | 0 | 1 | 0 |
| **Clear error** | None of the top 3 is a reasonable reading | 1 | 8 | 2 |
| **Total misses** (of 60) | | **14** | **32** | **10** |

Examples:
- **Partly right:** *"I changed my opinion halfway through the meeting when I saw my manager frowning"*, gold *People-pleasing*. BART answers *Mind reading* and *Fear response*, both listed as secondary gold labels.
- **Debatable gold:** *"I found one gray hair and spiraled into worrying about getting old and dying alone"*, gold *Catastrophizing*. The models answer *Rumination* ("spiraled") or *Loneliness* ("dying alone"). Both are defensible.
- **Neighboring label:** *"The car made a strange noise and I immediately started pricing new cars,"* gold *Catastrophizing*. DeBERTa-large answers *Fear response* first.
- **Literal-activity trap:** *"I reorganized my bookshelf instead of calling to cancel the subscription,"* gold *Avoidance coping*. The in-browser model answers *Control-seeking*, matching "reorganized" against "excessive planning or organizing".
- **Clear error:** *"I yelled at a driver who cut me off and stayed tense for an hour afterwards,"* gold *Anger defense*. The in-browser model answers *Loneliness*, *Fear* and *Withdrawal*.

## Finding 1: *Cognitive distortion* can't work as written

The label is sent to the model as *"Cognitive distortion: irrational or exaggerated thinking patterns."* The labeling guide defines it as a distortion **not covered by** *Catastrophizing*, *Black-and-white thinking* or *Mind reading*. That exclusion rule is invisible to a zero-shot model. The three dev rows are each a specific, named distortion:

| Row | Specific distortion | What the models chose instead |
|---|---|---|
| *"Our team project failed and I decided it was entirely my fault, even though five of us worked on it."* | Personalization | Shame reaction, Self-sabotage, Rumination |
| *"I feel stupid, so I must be stupid; I've stopped asking questions in class."* | Emotional reasoning | Shame reaction (all three models first) |
| *"I ignored ten nice comments on my post and spent the evening on the one negative one."* | Discounting the positive | Mind reading, Black-and-white thinking |

The models usually pick the emotional *consequence* (*Shame reaction*). That's often listed as the row's secondary gold label, so the answers are not random. Across dev and test, the label is in the top 3 for 10% (BART), 20% (in-browser) and 10% (DeBERTa-large) of its rows. Its median gold rank is 6.5 to 9 out of 20.

## Finding 2: the correction over-corrects each model's favorites

The label-bias correction subtracts each label's usual score. Labels a model scored high on everything get the biggest subtraction, and some of them were right when they were favored:

| Model | Labels that got worse by 30+ points (top-3, dev + test) | Usual-score rank |
|---|---|---|
| BART | Avoidance coping 100% → 50%; Uncertainty anxiety 100% → 70% | #1, #2 of 20 |
| in-browser | Anger defense 70% → 0%; Black-and-white thinking 80% → 20%; Sadness or loss 80% → 50% | #1, #3, #2 |
| DeBERTa-large | Anger defense 100% → 50% | #1 |

Meanwhile 10 labels (BART) and 6 labels (each DeBERTa model) improved by 30 or more points, so the correction is still a clear net gain. But it's a full subtraction. A partial one (subtract `α × baseline`, with α tuned on dev) would likely keep most of the gain while losing less on the favorites. The in-browser model's three *Anger defense* clear errors on dev come straight from this.

The correction also creates new favorites. After correction, BART puts *Shame reaction* first 28 times (10 rows have it as gold), and DeBERTa-large puts *Rumination* first 45 times (10 rows have it as gold). These labels score near zero on neutral sentences, so subtracting a very low baseline lifts them for any emotionally charged text.

## Finding 3: reaction instead of driver

Several gold labels describe *why* someone acted (self-sabotage, mind reading, black-and-white thinking), while the sentence mostly describes *what* they did. The models tend to label the visible action:

- *"I ghosted the recruiter right after they told me I was their top candidate."* Gold is *Self-sabotage*. All three models answer *Withdrawal* first, and two add *Shame*.
- *"I skipped the party because I figured nobody really wanted me there."* Gold is *Mind reading*; *Withdrawal* and *Loneliness* come first. The text even states the assumption ("I figured nobody…").
- *"I missed one gym session and quit the whole program."* Gold is *Black-and-white thinking*. The in-browser model answers *Avoidance*, *Withdrawal* and *Overwhelm*; DeBERTa-large gets it right.

Each sentence is compared with each label on its own, so nothing encourages the model to infer a motive from timing or contrast. That looked like a likely place for an LLM, which reads the whole situation, to do better. In the LLM run it didn't (see below): Qwen3-4B also misses all three examples above.

## Per-label results after correction (dev + test, all labeled rows)

| Label | Rows | BART top-3 | in-browser top-3 | DeBERTa-large top-3 |
|---|---|---|---|---|
| Rumination | 10 | 100% | 90% | 100% |
| Withdrawal | 10 | 90% | 90% | 90% |
| Loneliness or attachment distress | 9 | 67% | 100% | 67% |
| Shame reaction | 10 | 90% | 60% | 80% |
| Sadness or loss response | 10 | 90% | 50% | 90% |
| Fear response | 10 | 80% | 50% | 100% |
| Perfectionism | 10 | 70% | 70% | 80% |
| Jealousy or comparison distress | 10 | 80% | 40% | 90% |
| Overwhelm | 10 | 80% | 50% | 70% |
| Mind reading | 10 | 70% | 70% | 60% |
| Uncertainty anxiety | 10 | 70% | 60% | 60% |
| People-pleasing | 10 | 60% | 40% | 90% |
| Self-sabotage | 10 | 90% | 10% | 80% |
| Emotional suppression | 10 | 80% | 30% | 70% |
| Control-seeking | 10 | 90% | 40% | 50% |
| Catastrophizing | 10 | 80% | 10% | 70% |
| Black-and-white thinking | 10 | 30% | 20% | 100% |
| Avoidance coping | 10 | 50% | 40% | 60% |
| Anger defense | 10 | 80% | 0% | 50% |
| Cognitive distortion | 10 | 10% | 20% | 10% |

With 10 rows per label, each row moves a number by 10 points, so read this table for large gaps only.

Rows that **no** model gets in its top 3: 21 of 199. By gold label: Cognitive distortion 7, then Perfectionism, Uncertainty anxiety, Overwhelm and Mind reading 2 each, and six others 1 each.

## LLM-prompting baseline

`Qwen/Qwen3-4B-Instruct-2507` was prompted with all 20 labels and asked for the 3 most likely (see `eval/README.md` for the setup and overall results). With the labeling guide's definitions, chosen on dev, it reaches 54.0% top-1 and 75.5% top-3 on test. Top-3 per label, dev + test:

| Label | Qwen, guide | Qwen, short | BART | DeBERTa-large |
|---|---|---|---|---|
| Rumination | 100% | 100% | 100% | 100% |
| Fear response | 100% | 100% | 80% | 100% |
| Uncertainty anxiety | 100% | 100% | 70% | 60% |
| Avoidance coping | 100% | 100% | 50% | 60% |
| Perfectionism | 100% | 100% | 70% | 80% |
| Jealousy or comparison distress | 100% | 80% | 80% | 90% |
| Shame reaction | 90% | 80% | 90% | 80% |
| Sadness or loss response | 90% | 90% | 90% | 90% |
| Overwhelm | 90% | 90% | 80% | 70% |
| Loneliness or attachment distress | 89% | 78% | 67% | 67% |
| Control-seeking | 80% | 60% | 90% | 50% |
| Catastrophizing | 80% | 50% | 80% | 70% |
| Anger defense | 70% | 30% | 80% | 50% |
| People-pleasing | 70% | 70% | 60% | 90% |
| Emotional suppression | 70% | 90% | 80% | 70% |
| Withdrawal | 70% | 30% | 90% | 90% |
| Mind reading | 70% | 30% | 70% | 60% |
| Self-sabotage | 50% | 40% | 90% | 80% |
| Cognitive distortion | 30% | 60% | 10% | 10% |
| Black-and-white thinking | 10% | 10% | 30% | 100% |

BART and DeBERTa-large are shown with the corrections used above. As before, each row moves a number by 10 points.

What changes with an LLM:
- **It recovers 11 of the 21 rows that no zero-shot model gets.** The labels the zero-shot models were weakest on, *Avoidance coping* and *Uncertainty anxiety*, reach 100%.
- **The guide's definitions do most of the work.** The same model with the one-line descriptions is 10 points lower on test top-3. The biggest gains are *Withdrawal*, *Mind reading* and *Anger defense* (+40 points each) and *Catastrophizing* (+30). The short definitions do better only on *Cognitive distortion* (60% vs 30%) and *Emotional suppression*. This supports rewriting the descriptions the zero-shot models get (Recommendation 1).
- ***Cognitive distortion* improves but stays weak** (10% → 30%). On the three dev rows above, it's second or third twice and absent once; *Shame reaction* is still first for two of them.
- **Reaction instead of driver persists** (Finding 3). For the recruiter, party and gym examples, it answers *Fear response*, *Avoidance coping* or *Shame reaction*, never the gold label. *Self-sabotage* (50%) and *Black-and-white thinking* (10%) are its weakest labels, while DeBERTa-large gets *Black-and-white thinking* every time.
- **It has favorites too.** *Fear response* is its first guess 36 times and *Shame reaction* 27 times, each for 10 rows where it's the gold primary. These come from the model itself, not from a correction.

## Recommendations

1. **Redesign the label set.** Replace *Cognitive distortion* with the specific distortions it stands for (personalization, emotional reasoning, discounting the positive), each with a concrete description. Rewrite descriptions in terms of behavior and motive, for example *"assuming others think badly of you, then acting on that assumption"* instead of *"assuming others have negative thoughts or intentions without evidence"*. Measure the redesign on dev first, then check test once.
2. ~~**Try a partial correction.**~~ **Tried; it doesn't help** (see `eval/README.md`). α tuned on dev gave at most +2.1 points on test, within noise. Lowering α brings the over-corrected labels back, but costs more on the others. The over-correction needs a per-label remedy instead, such as the label redesign or better reference sentences.
3. **Report a lenient metric alongside top-3,** such as "any gold label in the top 3". Many misses include a secondary gold label, and the app shows three patterns, so this better reflects what users see.
4. ~~**Run the LLM-prompting baseline.**~~ **Done with Qwen3-4B** (see above). It's clearly better at the first guess and recovers half of the hardest rows, but it doesn't solve Finding 3. A Claude run is still to do; compare it with Qwen, since the evaluation set began as a Claude draft.
5. **Grow and diversify the data.** With 10 rows per label, per-label results move 10 points per row. Adding human-written rows would also test whether these findings hold beyond the draft's writing style.

## Reproduce

```bash
python eval/error_analysis.py \
  "BART=eval/results/<run>_zeroshot_facebook_bart-large-mnli:neutral-logit" \
  "in-browser=eval/results/<run>_zeroshot_MoritzLaurer_deberta-v3-xsmall-zeroshot-v1.1-all-33:neutral-logit" \
  "DeBERTa-large=eval/results/<run>_zeroshot_MoritzLaurer_deberta-v3-large-zeroshot-v2.0:neutral"
```

This prints the per-label, confusion and agreement tables, and writes the missed dev rows to `eval/results/dev_misses.csv` for reading. The miss categories were assigned by hand from that file.
