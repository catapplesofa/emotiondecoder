# Labeling Guide

This guide describes how to label the hand-labeled evaluation set in `data/handlabeled.csv`. Follow it every time you label, and give it to anyone who labels a second copy, so that labels mean the same thing across rows and across people.

## What a row is

Each row is one **behavior description**: a first-person sentence or two about something a person did, as a user would type it into Emotion Decoder. Each row gets labels from the **fixed label set** in `data/labels.csv`. Never invent new labels while labeling. If no label fits, use `none`.

| Column | Meaning |
|---|---|
| `id` | Stable row ID (`he-001`, ...). Never reuse or renumber. |
| `text` | The behavior description. |
| `primary` | The single best-fitting label. Required. Used for top-1 and top-3 accuracy. |
| `also_present` | 0–2 more labels that clearly apply too, separated by `\|`. Used for multi-label F1. |
| `split` | `dev` (tune thresholds and prompts on these) or `test` (held out; run once per baseline). |
| `labeler` | Who produced the labels: `claude-draft`, `yanyu`, or a second labeler's initials. |
| `reviewed` | Set to `y` once a human has checked and accepted or corrected the row. |
| `notes` | Why you hesitated, or what the alternative label was. Feeds the error analysis. |

## How to label a row

1. Read the text and ask: **what feeling or pattern most likely explains why this person did this?** Label the *driver*, not the surface action. "I cleaned my apartment instead of studying" is about avoidance, not about cleaning.
2. Pick the **primary** label: the one you would tell the person first.
3. Add **also_present** labels only if they are clearly supported by the text, not merely possible. Most rows need 0 or 1. Never more than 2.
4. Write a note if you hesitated between two labels.
5. Don't look at model predictions before labeling.

## Label definitions and boundaries

### Core emotional drivers

| Label | Use when | Not to be confused with |
|---|---|---|
| `fear_response` | Anxious or defensive reaction to a perceived threat, judgment or danger in the moment. | `uncertainty_anxiety`: the threat is *not knowing*. `catastrophizing`: the focus is on an imagined worst outcome. |
| `shame_reaction` | Hiding, withdrawing or self-attacking because the person feels inadequate or exposed. | `withdrawal`: pulling back for stress in general; shame needs the "I am bad / exposed" element. |
| `anger_defense` | Irritation, snapping, sarcasm or counterattack that protects the self. | `jealousy_comparison`: if the anger is about someone else's success, prefer jealousy. |
| `sadness_loss` | Low energy, heaviness or loss of interest after a loss or disappointment. | `withdrawal`: if the main point is avoiding people, prefer withdrawal and add sadness. |
| `overwhelm` | Too many demands at once; shutdown, freezing or meltdown from overload. | `avoidance_coping`: if one specific stressful task is being dodged, prefer avoidance. |
| `loneliness_attachment` | Seeking contact, reassurance or presence because of felt disconnection. | `people_pleasing`: the goal there is approval, not connection. |
| `jealousy_comparison` | Distress triggered by comparing oneself to others or a threat to status or a relationship. | `shame_reaction`: comparison can lead to shame; label the trigger as primary. |
| `uncertainty_anxiety` | Stress caused by ambiguity, waiting or lack of information or control. | `control_seeking`: if the behavior is an attempt to impose order, prefer control-seeking. |

### Coping patterns

| Label | Use when | Not to be confused with |
|---|---|---|
| `avoidance_coping` | Delaying, distracting or dodging a specific stressful task or topic. | `withdrawal`: avoiding *people*, not tasks. |
| `people_pleasing` | Putting others' approval or comfort above one's own needs. | `emotional_suppression`: hiding feelings without the approval motive. |
| `control_seeking` | Excessive planning, checking, organizing or micromanaging to reduce anxiety. | `perfectionism`: the goal there is flawlessness, not predictability. |
| `emotional_suppression` | Pushing feelings away, masking them, or numbing instead of feeling them. | `avoidance_coping`: avoiding a task vs. avoiding a feeling. |
| `withdrawal` | Pulling back socially or emotionally; going quiet, cancelling, disappearing. | `shame_reaction` (see above). |
| `rumination` | Repeatedly replaying past events or worries without resolution. | `catastrophizing`: future-focused worst cases; rumination is often past-focused loops. |
| `perfectionism` | Overly high standards; redoing, over-polishing, or not starting or finishing because it isn't good enough. | `black_white_thinking`: use that when the all-or-nothing *thought* is the point. |
| `self_sabotage` | Actions that undermine one's own goals, often right before success. | `avoidance_coping`: sabotage actively damages the goal, avoidance delays it. |

### Cognitive mechanisms

| Label | Use when | Not to be confused with |
|---|---|---|
| `cognitive_distortion` | A distorted thinking pattern **not covered by the three below**: overgeneralization, labeling, personalization, "should" statements, discounting positives, emotional reasoning. | Always prefer the more specific cognitive label if it fits. |
| `catastrophizing` | Jumping to the worst possible outcome from a small trigger. | `fear_response`: fear can exist without an imagined disaster. |
| `black_white_thinking` | All-or-nothing judgments: perfect or failure, friend or enemy, all or none. | `perfectionism` (see above). |
| `mind_reading` | Assuming without evidence what others think or feel, usually negatively. | `fear_response`: label mind-reading when the assumption about others is explicit. |

### `none`

Use `none` as primary when the behavior has no clear emotional driver (for example, a routine or enjoyable activity). These rows test whether a model over-labels. Leave `also_present` empty.

## Quality checks

- **Two-labeler agreement.** A second person labels 50 rows from the guide alone, without seeing your labels. Compute Cohen's kappa on `primary`. Where you disagree, improve this guide rather than just picking a winner.
- **Self-consistency.** After finishing, re-label 10 random rows from your first session without looking. If many change, tighten the definitions above.
- **Coverage.** Each label should be the primary label for at least 8 rows.

## Where the current set came from

`handlabeled.csv` (200 rows plus 8 `none` rows) was written and first labeled by Claude as a draft. All 208 rows were then reviewed by a human (`reviewed = y`) in a click-through review page that showed Claude's draft labels pre-selected:

- The primary label was changed on 1 row (he-057, loneliness → `none`).
- `also_present` was changed on 13 more rows. Rows where any label changed have `labeler` set to the reviewer; the rest keep `labeler = claude-draft`.
- No wording was edited.

**Known limitation: anchoring.** Because the draft labels were pre-selected, the reviewer agreeing on 207 of 208 primary labels may partly reflect anchoring rather than independent judgment. To measure this, a second person labels 50 rows blind (no labels shown); `data/second_labeler_items.csv` maps each of those items to its row here. If agreement with that labeler is much lower than 207/208, relabel a subset blind before trusting the set.

Mention in the write-up that the set began as an LLM draft. This matters because one baseline is LLM prompting: data written and labeled by an LLM may favor that baseline. Adding rows written from real situations, in your own words, also makes the set less stereotypical than LLM-written text.
