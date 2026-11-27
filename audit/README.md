# Core audit

Deterministic audit of the AgentSynth release (Tables 1-3) and the classifier
validation sample (Table 4).

```
code/      audit and validation scripts
data/      annotation rubric, blinded validation samples, human labels
results/   every output the paper cites
```

| Script | Purpose | Output |
|---|---|---|
| `audit_pipeline.py` | Rung-level mechanism audit over all 6,096 rungs: `done`, action counts, recorded vs. originally proposed labels, severity buckets (stdlib only) | `results/audit_results.json`, `audit_per_rung.csv`, `audit_report.md` |
| `recompute_table1.py` | Release-level audit: verifiability tiers, ladder escalation, the 148-family filtered core | `results/table1.json` |
| `check_step_cap_full.py` | Confirms every rewritten rung used exactly 10 actions | `results/_step_cap_check_full.json` |
| `_schema_probe.py` | Scans the trajectory schema (11 keys, no verifier or score field) | printed |
| `validate_audit.py` | LLM-judge validation of the three classifiers (OpenRouter) | `results/validation_results.json` |
| `validate_verif_tier_strong.py` | `gpt-5.1` probe on the verifiability tier | `results/validation_strong_judge.json` |
| `score_human_labels.py` | Scores the human labels in `data/human-annotated/` against the rule | printed |
| `audit_agentsynth.py` | Earlier single-file version of the audit, kept for the verbatim keyword lists | - |

```bash
export AGENTSYNTH_DIR=/path/to/AgentSynth        # holds all_tasks.jsonl and trajectory/
python code/audit_pipeline.py "$AGENTSYNTH_DIR/trajectory" results
python code/recompute_table1.py                   # fast, no network
export OPENROUTER_API_KEY=...                     # only to re-run the LLM judges
python code/validate_audit.py
python code/validate_verif_tier_strong.py
python code/score_human_labels.py "data/human-annotated/<file>.csv" verifiability_tier
```

Table 3 (severity by rung) is a count over `results/audit_per_rung.csv`:

```python
import csv, collections
rows = list(csv.DictReader(open('results/audit_per_rung.csv')))
by = collections.defaultdict(collections.Counter)
for r in rows:
    if r['contaminated'] == 'True':
        by[int(r['position'])][r['severity']] += 1
for p in sorted(by):
    c = by[p]; n = sum(c.values())
    print(p, n, c['total'], f"{100 * c['total'] / n:.1f}%")
```

Table 4 in the paper scores verifiability with either `ARTIFACT` sub-label counted
as `ARTIFACT`, and takes the severity column from the full-text judge rerun and the
two-annotator pack in `../analysis/` (the severity sample in `data/` showed judges
80-character previews).
