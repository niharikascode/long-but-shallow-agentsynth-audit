# Integrity-filtered subset: 148 AgentSynth families

The subset the paper reports as its usable core, released as data rather than as
a count. Family ids are 1-indexed and index `all_tasks.jsonl` in the public
AgentSynth release (line 1 = family 1).

## Selection

A family is included when all four hold:

1. its rung-6 instruction is in the **self-contained artifact** verifiability
   tier (keyword rule, `audit_pipeline.py` / `recompute_table1.py`)
2. **no rung** in the family had its label collapse to the literal `NONE`
3. its rung-1 text is **not degenerate** (non-empty, not `NONE`, English, >= 3 words)
4. **genuine escalation**: token Jaccard between rung 1 and rung 6 < 0.40

Funnel, matching Table 1 of the paper:

| stage | families |
|---|---|
| all | 1,016 |
| self-contained artifact tier | 303 |
| ... and no NONE-collapsed rung | 182 |
| ... and non-degenerate rung 1 | 173 |
| ... and genuine escalation (jaccard < 0.40) | **148** |

Excluded at the last step: 23 partial (0.40 <= j < 0.65),
2 collapsed (j >= 0.65), 9 degenerate rung-1.

## Caveats

These families pass an integrity and verifiability filter. That is not a claim
that their labels are correct: 148 families still contain rungs whose
labels were rewritten after budget exhaustion. The filter removes families whose
*release-level* structure is unusable, not every corrupted rung.

The verifiability tier is a keyword rule whose agreement with independent judges
is the weakest of the three classifiers in the paper; treat tier membership as
an estimate under a documented rule.

## Files

- `usable_core_148.csv` - family id, rung1-rung6 jaccard, all six instructions
- `usable_core_148.jsonl` - the same rows as JSON lines

Regenerate with `code/export_usable_core.py`, which imports the audit's own
classifier functions and asserts the counts still match `results/table1.json`.
