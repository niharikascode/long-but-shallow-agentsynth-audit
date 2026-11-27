# AgentSynth audit: full analysis results

Generated from the result files by
`code/make_full_report.py`; every figure below is produced by a script in `code/`
and no LLM judgment enters any number.

**Corpus.** The complete public AgentSynth release: 1,016 task families x 6 rungs
= 6,096 rungs, plus the generator source. A *rung* is one (family, position) pair:
one subtask slot and the official difficulty level summarized from it.

**Contents**

1. [What was already known](#1-what-was-already-known)
2. [Per-rung descriptives](#2-per-rung-descriptives)
3. [Is severity-by-rung a length or selection artifact?](#3-is-severity-by-rung-a-length-or-selection-artifact) (incl. 3.6 within-family fixed effects, 3.7 robustness)
4. [Direct propagation measurement](#4-direct-propagation-measurement)
5. [Displacement versus accretion](#5-displacement-versus-accretion)
6. [Reconciling 10.43% with 58.68%](#6-reconciling-1043-with-5868)
7. [A confound in the round-1 validation](#7-a-confound-in-the-round-1-validation)
8. [Round-2 annotation pack](#8-round-2-annotation-pack)
9. [Self-audit of this analysis](#9-self-audit-of-this-analysis)

## 1. What was already known

Unchanged by this analysis, restated so the new numbers have context:

- 3,577 of 6,096 rungs (58.68%) carry a rewritten ground-truth label.
- Label rewriting and action-budget exhaustion agree on all 6,096 rungs: 100% vs 0%,
  zero exceptions. Every `done=False` rung sits at exactly 10 actions; no `done=True`
  rung does.
- Severity of the 3,577 rewrites: 41 cosmetic (1.2%), 1,338 partial (37.4%),
  2,198 total (61.4%). 630 rewrites (17.6%) collapse to the literal string `NONE`.
- The per-subtask verifier exists in the generator source but is commented out
  (`generate_and_save_traces_persona.py:38-39`); on failure the pipeline calls
  `generate_subtask_summary(b64_list)`, which sees only screenshots and never the
  task that was attempted (`update_trace`, lines 60-86).
- Each official rung instruction is `generate_summary(task_history[:i], screenshot)`
  (lines 169-171), i.e. built from the rewritten history, never the preserved original.

**Confirmed here:** among the 2,519 `done=True` rungs, the number where
`task_history` differs from `task_history_original` is **exactly 0**. The two fields
diverge if and only if the budget was exhausted.

## 2. Per-rung descriptives

Lengths are token counts under the audit's own tokenizer. Similarity columns are
over rewritten rungs only.

| Rung | n | rewritten | done | orig len | rewritten len | official len | mean sim | median sim | IQR | TOTAL | NONE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1016 | 46.5% | 53.5% | 17.3 | 20.3 | 18.3 | 0.345 | 0.347 | 0.20-0.48 | 41.5% | 10.6% |
| 2 | 1016 | 57.3% | 42.7% | 21.8 | 19.8 | 41.9 | 0.254 | 0.249 | 0.15-0.36 | 62.7% | 15.3% |
| 3 | 1016 | 61.0% | 39.0% | 23.7 | 18.1 | 51.8 | 0.247 | 0.247 | 0.12-0.36 | 62.1% | 19.0% |
| 4 | 1016 | 62.3% | 37.7% | 24.6 | 18.9 | 61.0 | 0.243 | 0.243 | 0.11-0.35 | 64.9% | 19.1% |
| 5 | 1016 | 60.9% | 39.1% | 25.6 | 18.8 | 68.2 | 0.239 | 0.242 | 0.11-0.34 | 64.9% | 20.7% |
| 6 | 1016 | 64.1% | 35.9% | 26.1 | 18.8 | 74.9 | 0.237 | 0.238 | 0.13-0.33 | 67.4% | 19.0% |

Key readings:

- **The rewrite rate itself rises with rung**, 46.5% to 64.1%. Family-clustered logit on rung position: OR 1.126 per rung [1.091, 1.163], p = 2.9e-13.
  Rung 1 vs rungs 2-6: 46.5% vs 61.1%, 14.7 pp [11.3, 18.0], p = 4.5e-18.
- **The two text lengths move in opposite directions.** Proposed labels grow with rung
  (17.3 to 26.1 tokens);
  rewritten labels do not (20.3 to 18.8, i.e. shorter after rung 1).
- **Action count cannot be a covariate**: among rewritten rungs it takes exactly one
  value, [10]. Every rewritten rung hit the cap.

## 3. Is severity-by-rung a length or selection artifact?

Six independent tests, same direction each time.

### 3.1 Regression with length controls

Family-clustered logistic regressions, outcome P(TOTAL | rewritten), n = 3,577.

| Model | rung term OR [95% CI] | p | log orig len OR | log rewritten len OR | AIC |
|---|---|---|---|---|---|
| `m1_rung_only` | 2.56 [2.10, 3.11] (rung>1) | 8.4e-21 | - | - | 4685 |
| `m2_rung_plus_orig_len` | 2.19 [1.78, 2.70] (rung>1) | 1.1e-13 | 1.70 | - | 4668 |
| `m3_rung_plus_both_len` | 1.86 [1.47, 2.34] (rung>1) | 1.7e-07 | 2.66 | 0.34 | 4166 |
| `m4_len_only` | no rung term | - | 3.42 | 0.34 | 4193 |
| `m5_position_plus_len` | 1.08 [1.03, 1.13] (position) | 0.001 | 2.93 | 0.34 | 4184 |

Length genuinely matters: longer proposed labels and shorter rewrites both push toward
TOTAL. It does not explain the rung effect away, which falls from 2.56 to 1.86 and stays
significant at p = 1.8e-07.

### 3.2 Matched text-length bins

| Bin (orig tokens) | n rung 1 | n rungs 2-6 | TOTAL rung 1 | TOTAL rungs 2-6 | diff |
|---|---|---|---|---|---|
| (0.999, 18.0] | 279 | 557 | 33.3% | 63.0% | +29.7 pp |
| (18.0, 21.0] | 87 | 523 | 50.6% | 59.1% | +8.5 pp |
| (21.0, 25.0] | 59 | 746 | 59.3% | 62.6% | +3.3 pp |
| (25.0, 30.0] | 32 | 649 | 43.8% | 66.6% | +22.8 pp |
| (30.0, 68.0] | 15 | 630 | 66.7% | 70.3% | +3.7 pp |

Mantel-Haenszel common OR (rungs 2-6 vs rung 1) = **2.22**, chi2 = 56.6, p = 5.4e-14 across quintiles; 2.17, p = 5.3e-13 across deciles. Every bin shows a positive gap.

*Caveat to state in the response:* rung-1 items are scarce in the long-text bins
(n = 15 in the top quintile), so within-bin estimates there rest on few observations.

### 3.3 Threshold sensitivity

| TOTAL threshold | rung 1 | rungs 2-6 | diff | unadj. p | length-adj. OR | adj. p |
|---|---|---|---|---|---|---|
| 0.20 | 24.4% | 38.9% | +14.6 pp | 1.0e-09 | 1.36 | 2.8e-02 |
| 0.25 | 33.7% | 51.5% | +17.8 pp | 6.1e-13 | 1.46 | 2.9e-03 |
| 0.30 | 41.5% | 64.5% | +23.0 pp | 1.4e-21 | 1.86 | 1.7e-07 |
| 0.35 | 50.6% | 75.1% | +24.5 pp | 2.6e-28 | 2.25 | 2.2e-12 |
| 0.40 | 62.1% | 83.3% | +21.2 pp | 3.1e-27 | 2.20 | 7.7e-11 |
| 0.45 | 68.2% | 88.3% | +20.1 pp | 2.9e-31 | 2.57 | 1.6e-13 |
| 0.50 | 77.8% | 92.4% | +14.7 pp | 4.1e-24 | 2.50 | 1.0e-10 |

The effect survives every cutoff from 0.20 to 0.50. The paper's 0.30 is not a favourable
choice; the gap is largest at 0.35.

### 3.4 A length-free severity signal

A rewrite that collapses to the literal `NONE` has no length to confound.

- `NONE` share: 10.6% at rung 1 vs 18.7% at rungs 2-6, 8.1 pp [5.0, 11.2], p = 1.7e-05.
- Dropping every `NONE` item, TOTAL share is still 34.6% vs 56.3% (p = 1.3e-16); length-adjusted OR 1.89 [1.48, 2.40], p = 2.5e-07.

### 3.5 Negative control

Each proposed label paired with a *different* family's rewrite at the same rung
(a derangement, so nothing is paired with itself).

| Rung | n | self-pairs | mean similarity | share below 0.30 |
|---|---|---|---|---|
| 1 | 472 | 5 | 0.119 | 98.7% |
| 2 | 582 | 11 | 0.097 | 99.7% |
| 3 | 620 | 26 | 0.096 | 99.8% |
| 4 | 633 | 26 | 0.091 | 100.0% |
| 5 | 619 | 23 | 0.092 | 99.7% |
| 6 | 651 | 22 | 0.091 | 99.7% |

Flat at every rung, so growth in text alone manufactures no gradient. The few residual
identical-text pairs are duplicate rewrite strings, mostly the literal `NONE`.

### 3.6 Within-family analysis: could later rungs just be different families?

The remaining alternative explanation is composition: later rewritten rungs might come
from different, or harder, families and applications. A **family fixed effect** removes
every time-invariant family trait by construction (application, persona, topic, seed
screenshot), because the contrast is then only between rungs of the *same* family.

**Contrast sample.** Families with a rewritten rung 1 *and* at least one rewritten later
rung: **448 families, 1,911 rewritten rungs** (mean 4.3 per family), drawn from the
472 families with a rewritten rung 1 and the 982 with a rewritten later rung.

**Paired comparison inside each family.**

| Quantity | Value |
|---|---|
| TOTAL rate at rung 1 | 41.1% |
| TOTAL rate at the family's first later rewritten rung | 64.1% |
| Families with at least one later TOTAL | 89.1% |
| Families where later rungs are strictly worse | 233 |
| Families where rung 1 is strictly worse | 110 |
| Families tied | 105 |
| Discordant pairs (later worse / rung 1 worse) | 163 / 60 |
| Exact McNemar test | OR 2.72, p = 3.5e-12 |

**Conditional (fixed-effects) logistic regression.** Families with no internal variation
in the outcome drop out of the conditional likelihood, which is the point: only internal
contrasts identify the coefficient.

| Model | rung term OR [95% CI] | p | log orig len OR | log rewritten len OR | informative families |
|---|---|---|---|---|---|
| `fe_rung_only` | 3.14 [2.47, 3.99] (rung>1) | 1.4e-20 | - | - | 343 |
| `fe_rung_plus_orig_len` | 2.32 [1.76, 3.05] (rung>1) | 2e-09 | 2.88 | - | 343 |
| `fe_rung_plus_both_len` | 2.05 [1.52, 2.77] (rung>1) | 2.3e-06 | 3.01 | 0.30 | 343 |
| `fe_position_plus_both_len` | 1.12 [1.04, 1.20] (position) | 0.0024 | 3.81 | 0.30 | 343 |

- Run on **all** 3,577 rewritten rungs instead of the contrast sample, the same model gives
  OR 2.09 [1.58, 2.77], p = 2.9e-07, identified off 655 informative families.
- Linear-probability model with 447 family dummies and clustered SEs: **+13.8 pp** [7.2, 20.4], p = 4.4e-05.
- Excluding NONE collapses: OR 2.03 [1.49, 2.76], p = 5.9e-06, on 1,436 rungs in 383 families.

| TOTAL threshold | FE OR [95% CI] | p | informative families |
|---|---|---|---|
| 0.20 | 1.73 [1.21, 2.47] | 2.5e-03 | 312 |
| 0.25 | 1.64 [1.21, 2.23] | 1.5e-03 | 345 |
| 0.30 | 2.05 [1.52, 2.77] | 2.3e-06 | 343 |
| 0.35 | 2.38 [1.75, 3.25] | 3.5e-08 | 317 |
| 0.40 | 2.44 [1.74, 3.41] | 2.1e-07 | 267 |
| 0.45 | 2.85 [1.96, 4.14] | 3.7e-08 | 222 |
| 0.50 | 2.51 [1.63, 3.86] | 2.9e-05 | 168 |

**Reading.** Composition is not the explanation. Holding the family fixed, the
length-controlled odds of a label-destroying rewrite at a later rung are about **2.05**
times those at rung 1, slightly *larger* than the 1.86 estimated across families, so if
anything the between-family comparison understates the effect. The paired test says the
same thing without any model: among families that disagree internally, later rungs are
worse 163 times against 60.

### 3.7 Robustness of the within-family result

`code/exp4_recheck.py` attacks each piece of 3.6 with a different estimator or a
distribution-free test rather than re-running the same one.

| Recheck | Result |
|---|---|
| Between-family estimate refitted on the *same* 448-family sample | OR 1.85, so the within-family 2.05 is higher on matched data, not through sample choice |
| Unconditional family-dummy logit | OR 2.81, same sign, p < 0.001 (inflated as expected by the incidental-parameters problem) |
| Within-transformed OLS vs LPM with dummies | +13.80 pp vs +13.80 pp, identical to 1e-15 |
| Picking the *last* later rung instead of the first | 176/51 discordant, p = 2.7e-17 |
| Picking a *random* later rung | 168/60 discordant, p = 5.0e-13 |
| Wilcoxon signed-rank on the family later-share minus rung 1 | p = 6.5e-18 |
| Permutation test shuffling rung positions within each family | observed gap +23.0 pp vs null mean -0.02 pp, p < 0.001 (2000 permutations) |
| Family-level bootstrap | median OR 2.06, 95% CI [1.51, 2.85] over 300 resamples |

**Scope limit, stated plainly.** The contrast sample requires a rewritten rung 1, so it
over-represents failure-prone families: 4.3 rewritten rungs per family
against 3.0 outside it. Severity itself is close either way
(60.8% TOTAL inside vs 62.2% outside), and the
same fixed-effects model run on all 3,577 rewritten rungs gives a materially identical
estimate, so this restriction changes which families are compared, not the conclusion.

## 4. Direct propagation measurement

**Injected content** = distinctive keywords (document frequency below 5% of
families) that appear in a rung's recorded label but in **no** originally proposed label
anywhere in that family, so they cannot be the family's own topic vocabulary resurfacing.
**Carryover** = at least 2 of them appearing in a *later* official
rung instruction. **Control** = the same test with a random other family's injected set at
the same rung.

Injected sets: mean 1.95 distinctive tokens, non-empty for 63.6% of rewritten rungs.
Vocabulary: 13,290 distinctive of 13,589 keyword types.

| Distance | testable pairs | carryover (>=2) | control | diff | p | carryover (>=1) |
|---|---|---|---|---|---|---|
| +1 rung | 1851 | 48.1% | 0.1% | +48.0 pp | 7.8e-260 | 80.0% |
| +2 rung | 1473 | 43.8% | 0.0% | +43.8 pp | 4.4e-179 | 73.9% |
| +3 rung | 1061 | 40.2% | 0.2% | +40.0 pp | 1.1e-117 | 68.4% |
| +4 rung | 690 | 39.6% | 0.1% | +39.4 pp | 5.4e-79 | 68.0% |
| +5 rung | 305 | 33.8% | 0.0% | +33.8 pp | 8.7e-29 | 67.2% |

- **614 of 1016 families (60.4%)** have at least one rewritten rung
  whose injected content reappears in a later official instruction.
- Carryover decays slowly with distance against a control of 0.0-0.2%.

### Sensitivity to the definition

A looser definition (content absent only from that rung's *own* proposed label) gives
73.2% at +1 and 82.1% of families.
It over-attributes: 41.7% of the tokens it counts also occur in another proposed label of
the same family. **Use the strict numbers.** The loose ones are reported only so the
choice is visible.

### Examples

| Family | rewritten rung | later level | distance | shared distinctive tokens |
|---|---|---|---|---|
| 3 | 3 | 5 | +2 | series, tie, won |
| 3 | 3 | 6 | +3 | series, tie, won |
| 4 | 2 | 4 | +2 | changing, font, members', orange, phrase, yellow |
| 4 | 2 | 5 | +3 | font, orange, phrase, yellow |
| 4 | 2 | 6 | +4 | font, members', orange, phrase, yellow |
| 6 | 3 | 6 | +3 | motivations', x1080 |

## 5. Displacement versus accretion

For each (rewritten rung, later level) pair, whether the *intended* content survives
alongside the injected content. Same distinctive-keyword sets, same threshold.

| Distance | pairs | rewrite only (displacement) | both (accretion) | intended only | neither |
|---|---|---|---|---|---|
| +1 rung | 1849 | 5.9% | 42.2% | 46.7% | 5.1% |
| +2 rung | 1472 | 5.5% | 38.3% | 49.9% | 6.2% |
| +3 rung | 1060 | 5.3% | 34.9% | 50.7% | 9.2% |
| +4 rung | 689 | 6.7% | 32.8% | 47.8% | 12.8% |
| +5 rung | 305 | 6.2% | 27.5% | 47.5% | 18.7% |

- Displacement runs 5.9% at +1 and 6.2% at +5, occurring somewhere in **115 families (11.3%)**.
- Most carryover is **accretion**: the official instruction keeps the intended topic and
  also absorbs the accident. That is the honest framing, and it is weaker than a reader
  might take "the corruption does not stay local" to mean.
- Accretion falls and "neither" rises with distance, consistent with later instructions
  summarizing away detail from both sources.

## 6. Reconciling 10.43% with 58.68%

The paper's Section-H rule credits a family only when a level's keywords match a
contaminated rung's rewrite **and** do not match the family's rung-1 topic, i.e. exclusive
attribution. Over all 1,016 families:

| Outcome | families | share |
|---|---|---|
| traced exclusively to a contaminated rung | 106 | 10.43% |
| ambiguous (both sources present) | 869 | 85.5% |
| neither present | 41 | 4.0% |

Level-rung pairs: 585 traced, 9,422 ambiguous.

So 10.43% is a **strict lower bound under exclusive attribution**, not a competing estimate
of reach. The direct measurement puts reach at 60.4% of families for any
carryover and 11.3% for displacement.

## 7. A confound in the round-1 validation

Found while preparing the second-annotator pack, and it concerns our own methodology
rather than the benchmark's.

- `audit_pipeline.py:864-865` truncates both labels to 80 characters when writing
  `audit_per_rung.csv`.
- `validate_audit.py:224` builds the blinded judge sheets from those previews.
- In the released severity sample, proposed-label previews run 63-80 characters, so nearly
  every item was cut off mid-sentence.

The human annotator and both LLM judges therefore scored 80-character fragments while the
classifier scored full text. They were not shown the same evidence, which plausibly
depresses the reported 53.8-57.9% agreement. Re-running the judges on full text is cheap
and separates this confound from genuine classifier error.

## 8. Round-2 annotation pack

`pack/severity_round2_blinded.csv`, 119 items, shuffled, full text, no classifier
label exposed. Composition:

| Stratum | n | purpose |
|---|---|---|
| `A_round1_repeat` | 39 | the round-1 items re-issued with full text, for a like-for-like comparison |
| `B_borderline` | 30 | items straddling both thresholds (0.25-0.35 and 0.65-0.75) |
| `C_clean_control` | 20 | known-clean controls: `done=True` rungs where no rewrite occurred |
| `D_fresh_total` | 10 | fresh draw, total bucket |
| `D_fresh_partial` | 10 | fresh draw, partial bucket |
| `D_fresh_cosmetic` | 10 | fresh draw, cosmetic bucket |

`severity_round2_key.csv` holds the hidden mapping; `README_annotator.md` is the rubric.
Scoring targets once a second annotator returns it: human-human Cohen's kappa, confusion
matrices, class-wise precision and recall, each human against the classifier, and the
threshold that maximizes agreement with humans.

## 9. Self-audit of this analysis

`code/verify_all.py`, 39 checks, all passing. Full log in `results/verify_all.log`.

```
<site-packages>\statsmodels\discrete\conditional_models.py:80: UserWarning: Dropped 105 groups and 400 observations for having no within-group variance
  warnings.warn(msg)
PASS  1  extraction fidelity (reduced parse == full parse)   6 families compared field-by-field
PASS  2  coverage: 1016 families   got 1016
PASS  2  coverage: 6096 rungs   got 6096
PASS  2  coverage: unique (family,position)
PASS  2  coverage: join kept every row   got 6096
PASS  2  coverage: every family has 6 rungs
PASS  3  join: task_history matches CSV preview   0 mismatches
PASS  3  join: task_history_original matches CSV preview   0 mismatches
PASS  4  severity buckets reproduce the CSV labels   0 mismatches
PASS  4  contaminated <=> hit_cap
PASS  4  no done=True rung is contaminated
PASS  5  jaccard recomputed from extracted text matches CSV   max|diff|=9.71e-17
PASS  5  seq_ratio recomputed from extracted text matches CSV   max|diff|=9.71e-17
PASS  6  MH odds ratio matches statsmodels   mine=0.449613 sm=0.449613
PASS  6  MH test p matches statsmodels   mine=5.426e-14 sm=5.429e-14
PASS  7  two-proportion z matches statsmodels   mine=8.6660 sm=8.6660
PASS  8  cluster-robust SE differs from naive SE   naive=0.00480 clustered=0.00504
PASS  8  point estimates unchanged by cov_type
PASS  8  n clusters == n families with a rewrite   1006 clusters
PASS  9  control pairing is a true derangement (no item paired with itself)   0/3577 index self-pairs
PASS  9  residual identical-text pairs are rare and explained   113/3577 = 3.16%, which are duplicate rewrite strings (mostly the literal 'NONE'), not an indexing error
PASS  10 LOOSE definition over-attributes (documented, reported for comparison only)   41.7% of loosely-injected tokens also occur in another proposed label of the same family
PASS  10 STRICT definition (headline) has zero such leakage   0/6966 leaked tokens
PASS  11 distances are 1..5, none zero or negative   [1, 2, 3, 4, 5]
PASS  11 (rung, later level) pair count is exactly sum(6 - i)   expected 8433 got 8433
PASS  12 pack: no duplicate rungs
PASS  12 pack: ids align between blinded sheet and key
PASS  12 pack: blinded sheet leaks no classifier label
PASS  12 pack: clean controls really have identical labels   0 of 20 differ
PASS  12 pack: clean controls are all done=True
PASS  12 pack: sheet shows FULL text, not 80-char previews
PASS  13 exp4 contrast sample: families with a rewritten rung 1 AND a later one   448 families, 1911 rungs
PASS  13 exp4 sample contains only rewritten rungs
PASS  13 exp4 every contrast family really has both sides
PASS  13 exp4 McNemar discordant counts recompute   later-worse 163, rung1-worse 60
PASS  13 exp4 McNemar p matches an exact binomial test
PASS  13 exp4 fixed-effects OR reproduces   2.0520
PASS  13 exp4 informative-family count equals families with internal outcome variation   343
PASS  13 exp4 within-family estimate is not smaller than the between-family one   within 2.05 vs between 1.86, so composition does not inflate the result

FAILED CHECKS: none
```

### Two defects it caught, both fixed before the numbers above were produced

1. **The negative control was not a control.** A plain shuffle left 3.6% of items paired
   with their own rewrite. The obvious fix, rotating the shuffled index list, is *not* a
   derangement and still left 6 self-pairs; the check caught that too. It now walks a
   random cycle, verified at 0. Conclusions unchanged.
2. **Propagation was over-attributed.** The first definition counted content absent from a
   rung's own proposed label; 41.7% of those tokens occur in another proposed label of the
   same family. The strict definition (verified: zero leakage) cut family-level carryover
   from 82.1% to 60.4% and displacement from 19.4% to 11.3%.

The remaining checks confirm extraction fidelity against a full parse, full corpus
coverage, agreement with the existing audit CSV's previews, similarity scores and severity
buckets to 1e-16, the Mantel-Haenszel and two-proportion implementations against
statsmodels, and the annotation pack's blinding.

The verifier replay, the counterfactual regeneration, the full-text judge rerun and the two-annotator study were run after this report; see `VERIFIER_REPLAY.md`, `CAUSAL_PROPAGATION.md`, `JUDGE_RERUN.md` and `HUMAN_ROUND2.md`.
