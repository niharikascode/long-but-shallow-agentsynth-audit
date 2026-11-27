# Long but Shallow: Auditing the Label Integrity of an Automatically Generated Computer-Use Agent Benchmark

Code, results and annotation data for the EACL 2027 short paper. Paper: _link to be added_.

We audit the public release of [AgentSynth](https://github.com/sunblaze-ucb/AgentSynth) (1,016 task families,
6,096 rungs). The core audit is deterministic and needs no LLM.

## Layout

```
code/      audit and validation scripts (Python 3, standard library only)
results/   output files behind the paper's tables
data/      validation rubric, blinded samples, human labels
```

## Setup

Python 3.8+, standard library only. No packages to install.

The AgentSynth release (`all_tasks.jsonl`, `trajectory/`, about 6 GB) is not included. Download it into
`agentsynth/` at the repo root, or set `AGENTSYNTH_DIR` to its location:

```bash
hf download sunblaze-ucb/AgentSynth --repo-type dataset --local-dir agentsynth
cd agentsynth/trajectory && for z in *.zip; do unzip -q "$z"; done && cd ../..
```

The LLM-judge validation scripts call OpenRouter and need `OPENROUTER_API_KEY` (about $0.14 in total).

## Reproducing the results

| Paper element | Command | Output |
|---|---|---|
| Release-level audit (Table 1) | `python code/recompute_table1.py` | `results/table1.json` |
| Mechanism and severity | `python code/audit_pipeline.py` | `results/audit_results.json`, `results/audit_per_rung.csv`, `results/audit_report.md` |
| Step-budget check | `python code/check_step_cap_full.py` | `results/_step_cap_check_full.json` |
| LLM-judge validation | `OPENROUTER_API_KEY=... python code/validate_audit.py` | `results/validation_results.json` |
| Stronger-judge re-check | `OPENROUTER_API_KEY=... python code/validate_verif_tier_strong.py` | `results/validation_strong_judge.json` |
| Human-label agreement | `python code/score_human_labels.py data/human-annotated/<file>.csv <target>` | printed |

`<target>` is one of `verifiability_tier`, `ladder_escalation_genuineness`, `contamination_severity`.

## Citation

```bibtex
@inproceedings{gopal2027longbutshallow,
  title     = {Long but Shallow: Auditing the Label Integrity of an Automatically Generated Computer-Use Agent Benchmark},
  author    = {Gopal, Athira and Singh, Niharika and Krishnan, Aswanth},
  booktitle = {Proceedings of EACL 2027},
  year      = {2027}
}
```

## License

Apache-2.0 (see [`LICENSE`](LICENSE)). Sample excerpts in `data/` come from AgentSynth; see [`NOTICE`](NOTICE).
