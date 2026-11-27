# AgentSynth Corpus Audit: Step-Budget Censoring & Label Contamination

Trajectory root: `agentsynth/trajectory`
Files found: 1016  |  Files parsed OK: 1016  |  Bad files: 0
Total rungs: 6096 (expected 1016 families x 6 rungs = 6096)

All numbers below are exactly reproducible by re-running `audit_pipeline.py` against the raw files: no LLM calls, no network calls, no randomness.

## A. Step-budget censoring rate

- done=False rungs: 3577  |  done=True rungs: 2519
- Empirically detected cap (mode of action_count among done=False rungs): **10**
- **step_cap_hit_rate = P(action_count == detected_cap | done=False) = 100.00%**

- action_count stats | done=False: {'min': 10, 'median': 10, 'mode': 10, 'max': 10, 'n': 3577}
- action_count stats | done=True:  {'min': 0, 'median': 4, 'mode': 4, 'max': 9, 'n': 2519}

- Full distribution | done=False: `{10: 3577}`
- Full distribution | done=True:  `{0: 182, 1: 218, 2: 311, 3: 306, 4: 427, 5: 275, 6: 260, 7: 228, 8: 151, 9: 161}`

## B. Label contamination rate

| | contaminated | clean |
|---|---|---|
| done=True | 0 (0.00%) | 2519 (41.32%) |
| done=False | 3577 (58.68%) | 0 (0.00%) |

- **P(contaminated | done=False) = 100.00%**
- **P(contaminated | done=True)  = 0.00%**
- Exceptions to the done=False<->contaminated pattern: **0** (full list in `audit_exceptions.csv`)
- Of these, 630 rungs had task_history wiped to the literal placeholder 'NONE' (total content loss, not just a rewrite)

## C. Contamination severity

Thresholds (on `combined_sim` = mean of token-Jaccard and difflib SequenceMatcher ratio, both computed on `task_history_original` vs `task_history`):
- cosmetic: combined_sim > 0.7
- partial: 0.3 <= combined_sim <= 0.7
- total: combined_sim < 0.3

n_contaminated = 3577
- cosmetic: 41 (1.15%)
- partial: 1338 (37.41%)
- total: 2198 (61.45%)

### Extra check: does the rewrite match the recorded actual outcome (info_history) better than the original plan did?
- n_contaminated rungs with non-empty info_history: 3577
- of those, rewrite (task_history) closer to info_history than the original plan was: 2307 (**64.50%**)
  This directly tests whether the rewrite is a record of what actually happened rather than an arbitrary corruption.

### 10 most severe contaminated examples (lowest combined_sim), full text, not truncated

**1. family 1, position 2/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Copy a key argument against the effectiveness of biodiversity regulations from the ScienceDaily article and paste it into a text editor for future reference.
- RECORDED (contaminated): NONE

**2. family 2, position 1/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Check for and install the latest system updates using the Software Updater tool to ensure the computer is secure and up to date.
- RECORDED (contaminated): NONE

**3. family 2, position 5/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Add a text layer containing a copyright notice (e.g., '© 2024 John Doe') at the bottom-right corner of 'project_draft.xcf' using GIMP.
- RECORDED (contaminated): NONE

**4. family 2, position 6/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Add a visible 'DRAFT' watermark diagonally across the canvas in 'project_draft.xcf' using the GIMP text tool.
- RECORDED (contaminated): NONE

**5. family 5, position 2/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Complete the reCAPTCHA to verify your identity and continue logging in to Instagram.
- RECORDED (contaminated): NONE

**6. family 5, position 3/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Complete the reCAPTCHA to finish signing in to Instagram.
- RECORDED (contaminated): NONE

**7. family 5, position 5/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Complete the reCAPTCHA motorcycle verification to proceed logging into Instagram.
- RECORDED (contaminated): NONE

**8. family 5, position 6/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Check the latest comments on your most recent Instagram post to see what your fans are saying.
- RECORDED (contaminated): NONE

**9. family 12, position 2/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Search for an easy definition of 'shear stress' for engineering students.
- RECORDED (contaminated): NONE

**10. family 13, position 5/6** (done=False, combined_sim=0.0000, jaccard=0.0000, seq_ratio=0.0000, severity=total)
- ORIGINAL PLAN: Select your gender in the registration form for the band coaching service.
- RECORDED (contaminated): NONE

## D. Propagation

Meaningful overlap threshold: >= 2 shared keywords
- Contaminated rungs with at least one downstream rung to check: 2926
- Original topic permanently lost (never reappears downstream): 134 (**propagation_rate = 4.58%**)
- Original topic reappears downstream: 2792 cases (mean gap = 1.0842 rungs, median gap = 1.0000 rungs)

## E. Position dependence

| position | contamination rate | step-cap-hit rate (among done=False) |
|---|---|---|
| 1 | 46.46% | 100.00% |
| 2 | 57.28% | 100.00% |
| 3 | 61.02% | 100.00% |
| 4 | 62.30% | 100.00% |
| 5 | 60.93% | 100.00% |
| 6 | 64.07% | 100.00% |

- Contamination-rate trend across position: **upward (least-squares slope=0.0287 per position step)**
- Step-cap-hit-rate trend across position: **flat (least-squares slope=0.0000 per position step)**

## F. Co-occurrence of the two bugs (among done=False rungs)

| | contaminated | clean |
|---|---|---|
| hit cap | 3577 (100.00%) | 0 (0.00%) |
| did not hit cap | 0 (0.00%) | 0 (0.00%) |

- **Fraction of ALL contaminated rungs (any done value) that also hit the step cap: 100.00%**

## G. Verifier agreement

SKIPPED: no verifier/success/score field exists anywhere in the released data. Confirmed by a full-corpus key-set scan of all 1016 trajectory files (single consistent 11-key schema: thoughts, actions, commands, screenshots, done, task_history, task_history_original, info_history, persona, summary_task, task_levels -- see _schema_probe.log) and by inspecting all_tasks.jsonl, whose only keys are task_level_1..task_level_6. No substitute field was fabricated; this section is left empty rather than guessing.

## H. Downstream instruction impact (headline number)

Meaningful overlap threshold: >= 2 shared keywords
- Families: 1016
- **Families with >=1 task_levels entry tracing to a contaminated rung's rewrite (rather than the original rung-1 topic): 106 (10.43%)**
- Families where the signal was ambiguous (both original and contaminated keywords present, source undeterminable) and no clear trace found elsewhere: 869
- Total (level, rung) pairs classified as 'traced to contaminated': 585
- Total (level, rung) pairs classified as 'ambiguous': 9422

_Interpretation: this is a lexical-overlap proxy, not semantic understanding. Ambiguous cases are reported separately rather than forced into a binary classification, as requested._

## Insight 4. Actions/commands length consistency

Expected: len(actions) == len(commands) + 1 when done=True (trailing pseudo-action), len(actions) == len(commands) when done=False. Rungs where `done` is not a bool are flagged separately as 'malformed_done'.

- Rungs checked: 6096
- **Flagged: 0 (0.00%)**
- Breakdown by status: `{}`

## Insight 5. Grounding-failure signatures in raw commands

Duplicate commands: identical consecutive `commands` entries (whitespace-stripped). Click clusters: >= 3 consecutive click/doubleClick commands whose (x,y) points are all mutually within 150px.

- Rungs with >=1 duplicate-command run: 509 (**8.35%** of all rungs)
  - by done: done=True 2.78%  |  done=False 12.27%
- Rungs with >=1 click cluster: 1596 (**26.18%** of all rungs)
  - by done: done=True 5.16%  |  done=False 40.98%

### 10 longest duplicate-command runs

1. family 248 pos 4 (done=False): run_length=10 idx[0:9]  command=`pyautogui.write('password')`
2. family 248 pos 6 (done=False): run_length=10 idx[0:9]  command=`pyautogui.write('password')`
3. family 30 pos 6 (done=False): run_length=9 idx[1:9]  command=`pyautogui.press(['enter'])`
4. family 35 pos 2 (done=False): run_length=9 idx[1:9]  command=`pyautogui.press(['enter'])`
5. family 205 pos 5 (done=False): run_length=9 idx[0:8]  command=`pyautogui.write(' doctrine to be believed, and more a journey to be experienced.')`
6. family 420 pos 3 (done=False): run_length=9 idx[1:9]  command=`pyautogui.press(['enter'])`
7. family 207 pos 5 (done=False): run_length=8 idx[2:9]  command=`pyautogui.press(['enter'])`
8. family 343 pos 6 (done=False): run_length=8 idx[2:9]  command=`pyautogui.press(['tab'])`
9. family 492 pos 2 (done=False): run_length=8 idx[2:9]  command=`pyautogui.press(['enter'])`
10. family 527 pos 3 (done=False): run_length=8 idx[0:7]  command=`pyautogui.write('password')`

### 10 largest click clusters

1. family 155 pos 5 (done=False): size=10 idx[0:9]  points=[(637, 387), (627, 392), (619, 392), (676, 393), (671, 392), (654, 394), (630, 391), (618, 395), (613, 392), (656, 400)]
2. family 155 pos 6 (done=False): size=10 idx[0:9]  points=[(634, 392), (661, 394), (643, 399), (619, 395), (602, 391), (627, 393), (628, 395), (641, 394), (646, 393), (635, 391)]
3. family 203 pos 6 (done=False): size=10 idx[0:9]  points=[(941, 811), (965, 862), (969, 877), (992, 856), (1014, 903), (1025, 909), (1031, 860), (1031, 855), (986, 858), (1045, 846)]
4. family 231 pos 6 (done=False): size=10 idx[0:9]  points=[(1288, 144), (1363, 143), (1354, 151), (1295, 148), (1271, 143), (1366, 149), (1365, 148), (1366, 144), (1296, 148), (1366, 147)]
5. family 232 pos 3 (done=False): size=10 idx[0:9]  points=[(1197, 237), (1170, 242), (1181, 241), (1194, 242), (1190, 239), (1206, 239), (1200, 244), (1182, 241), (1192, 239), (1196, 241)]
6. family 232 pos 6 (done=False): size=10 idx[0:9]  points=[(1225, 240), (1191, 249), (1213, 240), (1182, 239), (1213, 242), (1196, 242), (1183, 242), (1220, 242), (1198, 241), (1255, 200)]
7. family 257 pos 6 (done=False): size=10 idx[0:9]  points=[(1215, 373), (1215, 375), (1221, 390), (1212, 380), (1215, 378), (1211, 378), (1218, 375), (1229, 376), (1215, 371), (1213, 374)]
8. family 289 pos 4 (done=False): size=10 idx[0:9]  points=[(817, 49), (811, 114), (785, 171), (797, 169), (802, 170), (791, 178), (781, 170), (794, 169), (804, 170), (789, 172)]
9. family 302 pos 3 (done=False): size=10 idx[0:9]  points=[(175, 532), (116, 535), (175, 519), (174, 493), (143, 526), (155, 479), (232, 570), (239, 535), (135, 522), (247, 532)]
10. family 302 pos 4 (done=False): size=10 idx[0:9]  points=[(164, 528), (152, 533), (166, 532), (207, 532), (121, 563), (148, 533), (160, 547), (243, 534), (176, 522), (230, 532)]

## Insight 6. Persona composition / stance scan

**LEXICAL FIRST-PASS ONLY -- requires human review before any bias claim is made. Simple substring matching on a small starter lexicon; no semantic understanding, no negation handling (e.g. a persona saying 'not skeptical' would still count as skeptical).**

- Families: 1016  |  Unique personas: 1014

Stance lexicon used (starter lexicon + 3 additions found in real persona text, see code comments for justification):
- skeptical/against: ['skeptical', 'against', 'critic', 'critical', 'oppose', 'opponent', 'doubt', 'distrust', 'questioning']
- supportive/for: ['support', 'advocate', 'advocacy', 'champion', 'favor', 'endorse', 'believe in', 'proponent']

| stance category | count | % of families |
|---|---|---|
| skeptical/against | 27 | 2.66% |
| supportive/for | 62 | 6.10% |
- Both categories present: 3  |  Neither present: 930

Top 50 keywords across all personas (stopwords removed):
`local(54), student(53), fan(50), history(44), music(41), owner(39), young(33), retired(33), enthusiast(33), political(32), seeking(32), school(30), guidance(29), passionate(26), studying(26), but(25), science(25), teacher(25), fellow(24), provides(24), professor(24), interested(22), high(22), advice(22), art(22), professional(22), often(22), engineer(21), shares(21), specializing(21), health(21), artist(21), known(20), business(20), university(20), traditional(19), research(19), community(18), historian(18), interest(18), expertise(18), experienced(17), historical(17), looking(17), technology(17), experience(17), time(17), believes(17), journalist(17), member(16)`

## Insight 7. Screenshot payload dominance (storage/reproducibility)

**LIMITATION/CAVEAT for the paper's discussion section, not a defect to fix: screenshots are the ground truth of what the agent saw, but their size makes independent pixel-level re-verification of the released corpus expensive.**

- Sample size: 25 files (evenly spaced across the full sorted file list)
- Mean screenshot fraction of file size: **99.86%**
- Median screenshot fraction of file size: 99.95%
- Mean raw file size: 56.67 MB  |  Mean stripped (text-only) file size: 39.74 KB
- Extrapolated to full corpus (1016 files): **raw ~57.6 GB** vs. **text-only ~0.040 GB**

## Analysis: synthesizing Insights 1-7

All numbers below are pulled directly from the sections above and from
`audit_correlation_numbers.json` (independently re-derived from `audit_per_rung.csv`
as a cross-check; both agree exactly). No re-reading of raw task text or LLM
judgment was used to produce any number cited here — only the reasoning
connecting them is new.

**1. Do grounding-failure signatures concentrate in `done=False` and correlate
with hitting the step cap?**
Yes on concentration: 50.82% (1818/3577) of `done=False` rungs carry >=1
grounding-failure signature (duplicate command or click cluster), versus 7.86%
(198/2519) of clean `done=True` rungs — a ~6.5x enrichment. But the "AND hit
the cap" framing collapses to the same number: since `step_cap_hit_rate` among
`done=False` is 100.00% (Section A — *every* `done=False` rung sits at the
cap), "grounding failure AND hit cap" among `done=False` rungs is numerically
identical to "grounding failure" among `done=False` rungs (both 50.82%,
`pct_done_false_hitcap_AND_grounding` == `pct_done_false_with_grounding_signature`
in the JSON). That is not an independent correlation, it is a tautology given
cap-hitting is universal among failures. The informative fact is the
complement: **~49% of step-cap-hit rungs (1759/3577) show no duplicate-command
or click-cluster signature at all.** So grounding failure, as measured here, is
a real and major contributor to budget exhaustion but not the majority
mechanical explanation — roughly half of censored rungs burn their 10 steps
some other way (long typing/scrolling sequences, wrong-app navigation, genuinely
longer tasks, or failure modes this signature set doesn't capture). This is
co-occurrence, not a proven causal test.

**2. Does contamination rate (Insight 2) correlate with grounding-failure rate
(Insight 5)?**
Mechanically, contamination and `done=False` are the *same set*: Section B
shows a 100%/0% split with 0 exceptions, and a direct row-by-row re-check of
all 6096 rungs in `audit_per_rung.csv` confirms zero mismatches between
`contaminated` and `done==False`. So `P(grounding signature | contaminated)` =
`P(grounding signature | done=False)` = 50.82% by construction, not as a fresh
finding. The practically important part is what this implies: label rewriting
is **not** selectively triggered by visible struggle — it fires uniformly on
every `done=False` rung regardless of whether a mechanical grounding-failure
signature is present. Of the 3577 contaminated rungs, 1818 (50.82%) show a
duplicate-command or click-cluster signature and 1759 (49.18%) do not. This
gives **partial, not full**, support for the "accident got laundered into
ground truth" story: it is well-evidenced for the ~51% with a visible retry/
misclick pattern, but for the other ~49% the raw commands alone don't show a
mechanical reason for the failure, so the "laundered accident" framing should
be stated as one major contributor among possibly several, not the sole
explanation for contamination.

**3. Does the persona lexical scan (Insight 6) show concentration or skew?**
Stance coverage is thin: 91.5% of personas (930/1016) trigger neither the
skeptical/against nor supportive/for lexicon at all. Of the ~8.5% that do,
supportive/for (6.10%, 62/1016) outnumbers skeptical/against (2.66%, 27/1016)
by roughly 2.3x, with 3 personas triggering both. Given the method is
substring matching with no negation handling (per the report's own caveat),
this is at most a weak directional signal on a small base (89 total hits out
of 1016 personas) — **not** strong enough to call a bias finding. Topically,
the top-50 keyword table (`student`, `local`, `fan`, `history`, `music`,
`owner`, `young`, `retired`, `enthusiast`, `teacher`, `engineer`, `artist`...)
reads as demographic/hobbyist/professional variety rather than concentration
on one ideological axis — only `political` (32 occurrences) and
advice/guidance-giving roles hint at opinion-bearing personas at all. Net:
no dramatic skew is visible at the lexical level, with a mild
supportive-leaning tilt where stance language exists — this is a first-pass
lexical read only and requires human/semantic review before any bias claim,
per the flag already in the Insight 6 section above.

**4. What fraction of the dataset does Insight 7 imply, and does that support
"nobody outside the original team can feasibly re-verify this pixel-by-pixel"?**
Extrapolated full-corpus size: **~57.6 GB raw vs. ~0.040 GB (40 MB) text-only**
— screenshots are ~99.93% of total dataset weight, a ~1440x blow-up over the
structured data alone. 57.6 GB is a real but *moderate* storage barrier — it
is downloadable on a consumer connection/SSD in a few hours, not an
infeasible multi-TB transfer. So the raw byte count alone only partially
supports the "cannot feasibly re-verify" claim. The stronger part of that
claim is not bytes but **labor**: pixel-by-pixel re-verification means
visually inspecting screenshots across up to 6096 rungs (up to 10 per rung),
i.e. tens of thousands of images, which is a throughput bottleneck
independent of file size. The claim is better stated as "impractical to
hand-verify at the corpus's full scale" rather than "cannot be downloaded" —
Insight 7's number supports the former solidly and the latter only weakly.

**5. Given Insights 1-7 together, which single root cause explains the most
defects, and which defects are genuinely independent?**
The dominant root cause is the **fixed step-budget cap (10 commands) paired
with automatic post-hoc relabeling whenever `done=False`**. Evidence this is a
designed pipeline behavior rather than noisy corruption: `step_cap_hit_rate`
is exactly 100.00% for all 3577 `done=False` rungs (Section A); contamination
is a perfect 100%/0% split keyed on `done`, with 0 exceptions across the full
corpus (Section B/F); and Insight 4's actions/commands length-consistency
check flags **0 of 6096 rungs (0.00%)** — the bookkeeping (`done`,
`actions`/`commands` lengths) is perfectly self-consistent, meaning the
`done=False` -> relabel behavior is systematic, not accidental noise. This one
mechanism directly explains Insight 1 (step-budget censoring), Insight 2
(label contamination), Insight 3's blind spot (endpoint-only Jaccard can't see
a mid-ladder relabel), and Section H's downstream propagation (10.43% of
families trace at least one official `task_levels` entry to a contaminated
rewrite). Grounding failure (Insight 5) is a genuinely separate, **partial**
sub-cause: it mechanically explains ~51% of why rungs hit the cap/get
contaminated, but not the other ~49%, so it should be reported as a major
contributing factor, not folded into the root cause. Persona composition
(Insight 6) and screenshot storage overhead (Insight 7) are **independent**
of the step-cap/contamination mechanism entirely — one is a dataset-content
composition question, the other a dataset-distribution/reproducibility
question — and should be reported as standalone limitations rather than
symptoms of the labeling-pipeline root cause.

