# Long but Shallow: AgentSynth label-integrity audit

Code, data, and results for *Long but Shallow: Auditing the Label Integrity of an
Automatically Generated Computer-Use Agent Benchmark* (EACL 2027).

The audit reads the public AgentSynth release and its generator source. The core
numbers are deterministic (no LLM judgment); LLM calls are used only for the
classifier validation, the verifier replay, and the counterfactual regeneration,
and all their responses are cached in `analysis/results/`.

```
audit/      core audit: release-level tiers, rung-level mechanism, validation sample
analysis/   length/selection controls, carryover, within-family tests, verifier
            replay, counterfactual regeneration, full-text judge rerun, the
            119-item two-annotator pack, and the 148-family filtered subset
```

## Where each result comes from

| Paper element | Script | Output |
|---|---|---|
| Table 1 (release-level audit) | `audit/code/recompute_table1.py` | `audit/results/table1.json` |
| Table 2 (mechanism audit) | `audit/code/audit_pipeline.py` | `audit/results/audit_results.json`, `audit_per_rung.csv` |
| Table 3 / Fig. 1 (severity by rung) | `audit/results/audit_per_rung.csv` | see `audit/README.md` |
| Table 4 / Fig. 2 (validation) | `audit/code/validate_audit.py`, `validate_verif_tier_strong.py`, `score_human_labels.py`; `analysis/code/rerun_severity_judges.py`, `score_round2_annotations.py`, `arxiv_extra_checks.py` | `audit/results/validation_*.json`, `analysis/results/severity_judges_cache.jsonl`, `round2_annotations.json` |
| §4.4, Table 6 (verifier replay) | `analysis/code/verifier_replay_full.py`, `score_verifier_replay.py` | `analysis/results/verifier_full/` |
| §4.5, Tables 7-9 (robustness) | `analysis/code/exp1_length_selection.py`, `exp4_within_family.py`, `exp4_recheck.py` | `analysis/results/exp1_results.json`, `exp4_*.json` |
| §4.6, Table 10 (carryover, 10.43%) | `analysis/code/exp2_propagation.py`, `exp2b_carryover_breakdown.py` | `analysis/results/exp2*_results.json` |
| §4.6 counterfactual regeneration | `analysis/code/exp5_causal_propagation.py`, `score_causal_propagation.py` | `analysis/results/causal_propagation/` |
| Tables 5, 11, 12 (annotation pack) | `analysis/code/exp3_build_annotation_pack.py`, `score_round2_annotations.py` | `analysis/pack/`, `analysis/results/round2_annotations.json` |
| 148-family filtered subset | `analysis/code/export_usable_core.py` | `analysis/release/` |

"Round 1" in file names is the original 40/31/39-item validation sample;
"round 2" is the 119-item full-text pack labelled by two annotators.

## Setup

```bash
pip install -r requirements.txt
```

The AgentSynth release (`all_tasks.jsonl`, `trajectory/*.zip`) and its generator
source are not included. Point the scripts at them with environment variables:

| Variable | Points to |
|---|---|
| `AGENTSYNTH_DIR` | the AgentSynth dataset folder (holds `all_tasks.jsonl` and `trajectory/`) |
| `AGENTSYNTH_SRC` | the generator source folder (`agentsynth/`, holds `prompts.py`) |
| `AGENTSYNTH_TRAJ` | optional; the `trajectory/` folder if it lives elsewhere |
| `OPENROUTER_API_KEY`, `OPENAI_API_KEY` | only for re-running LLM calls; cached responses are included |

`analysis/data/rung_text.jsonl` holds the text fields of all 6,096 rungs (screenshots
stripped), so most analyses run without the 35 GB trajectory release.

## Data

Rung text, task ids, and the filtered subset are derived from AgentSynth, released
under Apache-2.0. Family ids are 1-indexed lines of `all_tasks.jsonl`.

## License

Apache-2.0 (see `LICENSE`). AgentSynth-derived material is listed in `NOTICE`.
