# Additional analyses

Robustness tests, carryover, verifier replay, counterfactual regeneration, the
full-text judge rerun, and the two-annotator pack. Everything reads
`data/rung_text.jsonl` (text fields of all 6,096 rungs, screenshots stripped) and
the core audit outputs in `../audit/results/`.

```
code/      analysis scripts (paths.py holds every location)
data/      rung_text.jsonl, rungs.jsonl
results/   result JSONs, LLM response caches, self-audit logs
pack/      the 119-item severity annotation pack: blinded sheet, key, both annotators' labels
release/   the 148-family integrity-filtered subset of AgentSynth
*.md       write-ups generated from the result files
```

## Scripts

| Script | Purpose |
|---|---|
| `extract_text.py` | Builds `data/rung_text.jsonl` from the trajectory zips (slow, reads ~35 GB; output included) |
| `exp1_length_selection.py` | Per-rung descriptives, length-controlled logits, matched length bins (Mantel-Haenszel), threshold sweep, NONE-only test, negative control |
| `exp4_within_family.py`, `exp4_recheck.py` | Within-family tests: paired McNemar, conditional logit, LPM, and independent rechecks |
| `exp2_propagation.py` | Carryover of rewrite-injected words into later official instructions, by distance, against a cross-family control |
| `exp2b_carryover_breakdown.py` | Splits carryover into displacement and accretion |
| `exp5_causal_propagation.py`, `score_causal_propagation.py` | Counterfactual regeneration of rung-6 instructions from the rewritten vs. intended history (`gpt-4.1`) |
| `verifier_replay_pilot.py`, `verifier_replay_full.py`, `score_verifier_replay.py` | Re-enables the release's disabled `SYS_VERIFIER` on stored screenshots (`gpt-4.1-mini`) |
| `rerun_severity_judges.py`, `make_judge_report.py` | Full-text severity judge rerun and its report |
| `exp3_build_annotation_pack.py` | Builds the 119-item blinded pack |
| `score_round2_annotations.py` | Scores both annotators against the rule and each other; threshold search |
| `arxiv_extra_checks.py` | Cochran-Armitage trend on the replay, merged-ARTIFACT verifiability agreement, per-annotator threshold agreement |
| `export_usable_core.py` | Writes the 148-family subset to `release/` |
| `check_judge_truncation.py`, `recheck_judge_truncation.py` | Documents that the original severity judges saw 80-character previews |
| `verify_all.py` | Self-audit of the analysis (expect `FAILED CHECKS: none`) |
| `make_full_report.py`, `check_report.py` | Writes `ANALYSIS_RESULTS.md` and fact-checks it against the data |
| `test_*.py` | Offline readiness tests for the API scripts (network stubbed, no spend) |

## Reproducing

```bash
cd code
python exp1_length_selection.py
python exp2_propagation.py
python exp2b_carryover_breakdown.py
python exp4_within_family.py
python exp4_recheck.py
python verify_all.py          # needs AGENTSYNTH_DIR for the extraction-fidelity checks
python make_full_report.py
python check_report.py        # expect: FAILED: none
```

The API scripts resume from their caches in `results/`, so re-running them with
the caches present makes no calls. Locations are set in `code/paths.py` and can be
overridden with `ANALYSIS_DIR` (this folder), `AUDIT_PKG` (`../audit`),
`AGENTSYNTH_DIR`, `AGENTSYNTH_TRAJ`, and `AGENTSYNTH_SRC`.

## Notes

- Use the strict carryover definition (60.4% of families). A looser definition,
  which ignores only the rung's own proposed subtask, gives 82.1% but over-counts.
- The negative control is a derangement, not a plain shuffle.
- File names with `round1` refer to the original validation sample; `round2` to
  the 119-item full-text pack.
