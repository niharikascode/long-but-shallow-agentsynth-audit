"""Shared locations. Every path can be overridden with an environment variable
so the pack runs on another machine without editing code.

  ANALYSIS_DIR      this folder's parent (holds code/ data/ results/ pack/)
  AUDIT_PKG         the ACL submission package (acl-2), for audit_per_rung.csv
                    and audit_pipeline.py, whose tokenizer we reuse verbatim
  AGENTSYNTH_TRAJ   the AgentSynth release's trajectory/ directory of zips
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("ANALYSIS_DIR", os.path.dirname(HERE))

DATA = os.path.join(BASE, "data")
RESULTS = os.path.join(BASE, "results")
PACK = os.path.join(BASE, "pack")

PKG = os.environ.get(
    "AUDIT_PKG",
    os.path.join(os.path.dirname(BASE), "audit"))
ZIPDIR = os.environ.get(
    "AGENTSYNTH_TRAJ",
    os.path.join(os.environ.get("AGENTSYNTH_DIR", "AgentSynth"), "trajectory"))

AUDIT_CSV = os.path.join(PKG, "results", "audit_per_rung.csv")
AUDIT_RESULTS = os.path.join(PKG, "results", "audit_results.json")
PIPELINE = os.path.join(PKG, "code", "audit_pipeline.py")
ROUND1_SEVERITY = os.path.join(PKG, "data", "blinded_sample_contamination_severity.csv")

RUNG_TEXT = os.path.join(DATA, "rung_text.jsonl")

for _d in (DATA, RESULTS, PACK):
    os.makedirs(_d, exist_ok=True)
