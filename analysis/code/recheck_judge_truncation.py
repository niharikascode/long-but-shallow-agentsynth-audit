"""Recheck of the truncation finding, testing the claims rather than restating them.

  T1  severity previews really are full_text[:80], item by item
  T2  ladder and verifiability sheets really carry UNtruncated source text
      (compared against all_tasks.jsonl, not inferred from length)
  T3  what each judge prompt actually interpolated, read from the prompt builders
  T4  the human-annotated sheets carry the same text the LLM judges saw
  T5  the 23% self-disagreement figure, recomputed with an independent
      bucketing implementation and checked for join errors
  T6  is 23% a fluke of these 39 items? same test on all 3,577 rewritten rungs
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import PKG, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, importlib.util, re, difflib
import pandas as pd, numpy as np

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
DATA, CODE = os.path.join(PKG, "data"), os.path.join(PKG, "code")
ALL_TASKS = os.path.join(os.environ.get("AGENTSYNTH_DIR", "AgentSynth"), "all_tasks.jsonl")
fails = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


full = []
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        for i in range(len(th)):
            full.append(dict(family_id=d["family_id"], position=i + 1,
                             full_new=th[i] or "",
                             full_orig=(tho[i] if i < len(tho) else "") or ""))
full = pd.DataFrame(full)

# ---------------------------------------------------------------- T1
sev = pd.read_csv(os.path.join(DATA, "blinded_sample_contamination_severity.csv"))
m = sev.merge(full, on=["family_id", "position"], how="left", validate="one_to_one")
check("T1 severity sheet joins 1:1 to the release with no missing rows",
      m.full_orig.notna().all() and len(m) == len(sev), f"{len(m)} items")
exact = ((m.task_history_original_preview.fillna("") == m.full_orig.str[:80]) &
         (m.task_history_preview.fillna("") == m.full_new.str[:80]))
check("T1 every severity preview is exactly full_text[:80]", bool(exact.all()),
      f"{int((~exact).sum())} mismatches")

# ---------------------------------------------------------------- T2
tasks = [json.loads(l) for l in open(ALL_TASKS, encoding="utf-8")]
lad = pd.read_csv(os.path.join(DATA, "blinded_sample_ladder_escalation_genuineness.csv"))
ver = pd.read_csv(os.path.join(DATA, "blinded_sample_verifiability_tier.csv"))


def task_level(fid, lvl):
    return tasks[fid - 1].get(f"task_level_{lvl}", "")


lad_ok = all(str(r.l1) == task_level(int(r.family_id), 1) and
             str(r.l6) == task_level(int(r.family_id), 6) for _, r in lad.iterrows())
check("T2 ladder sheet carries the FULL rung-1 and rung-6 instructions", lad_ok,
      f"{len(lad)} items compared against all_tasks.jsonl")
ver_ok = all(str(r.text) == task_level(int(r.family_id), 6) for _, r in ver.iterrows())
check("T2 verifiability sheet carries the FULL rung-6 instruction", ver_ok,
      f"{len(ver)} items compared against all_tasks.jsonl")
check("T2 so the truncation defect is confined to the severity task",
      lad_ok and ver_ok and bool(exact.all()))

# ---------------------------------------------------------------- T3
src = open(os.path.join(CODE, "validate_audit.py"), encoding="utf-8").read()
prompts = re.findall(r"lambda it: f\"(.{0,160})", src)
print("\n   prompt builders found in validate_audit.py:")
for p in prompts:
    print("     " + p.replace("\\n", " / ")[:120])
sev_prompt = [p for p in prompts if "task_history" in p]
oth_prompt = [p for p in prompts if "task_history" not in p]
check("T3 only the severity prompt interpolates preview fields",
      len(sev_prompt) == 1 and all("preview" not in p for p in oth_prompt),
      f"{len(sev_prompt)} preview-fed prompt, {len(oth_prompt)} full-text prompts")

# ---------------------------------------------------------------- T4
hdir = os.path.join(DATA, "human-annotated")
hsev = [f for f in os.listdir(hdir) if "severity" in f][0]
h = pd.read_csv(os.path.join(hdir, hsev))
same_items = set(zip(h.family_id, h.position)) == set(zip(sev.family_id, sev.position))
merged = h.merge(sev, on=["family_id", "position"], suffixes=("_h", "_b"))
# the human sheet came back through a spreadsheet, which strips trailing
# whitespace, so compare stripped text
def col_eq(a, b):
    return (merged[a].fillna("").str.rstrip() == merged[b].fillna("").str.rstrip())
same_text = bool(col_eq("task_history_original_preview_h",
                        "task_history_original_preview_b").all() and
                 col_eq("task_history_preview_h", "task_history_preview_b").all())
raw_diff = int((~(merged.task_history_original_preview_h.fillna("") ==
                  merged.task_history_original_preview_b.fillna(""))).sum() +
               (~(merged.task_history_preview_h.fillna("") ==
                  merged.task_history_preview_b.fillna(""))).sum())
check("T4 the human annotator saw the same truncated text as the LLM judges",
      same_items and same_text,
      f"{len(h)} items; {raw_diff}/78 cells differ only by a trailing space the "
      f"spreadsheet stripped")
check("T4 the human sheet has labels for every item",
      int(h.your_label.notna().sum()) == len(h), f"{int(h.your_label.notna().sum())}/{len(h)}")

# ---------------------------------------------------------------- T5
aud = pd.read_csv(AUDIT_CSV)
m = m.merge(aud[["family_id", "position", "combined_sim", "severity"]],
            on=["family_id", "position"], how="left", validate="one_to_one")
check("T5 classifier labels in the audit CSV reproduce from full text",
      bool((m.apply(lambda r: ap.combined_similarity(r.full_orig, r.full_new), axis=1)
            .round(9) == m.combined_sim.round(9)).all()))


def bucket_independent(sim):
    """Re-implemented from the thresholds in audit_pipeline, not imported."""
    if sim > 0.70:
        return "cosmetic"
    if sim < 0.30:
        return "total"
    return "partial"


m["sev_full"] = m.combined_sim.map(bucket_independent)
check("T5 independent bucketing matches the CSV's severity labels",
      bool((m.sev_full == m.severity).all()), f"{int((m.sev_full != m.severity).sum())} differ")
m["sim_prev"] = m.apply(lambda r: ap.combined_similarity(r.full_orig[:80], r.full_new[:80]), axis=1)
m["sev_prev"] = m.sim_prev.map(bucket_independent)
n_flip = int((m.sev_prev != m.sev_full).sum())
check("T5 preview-vs-full self-disagreement is 9/39 (23%)", n_flip == 9,
      f"{n_flip}/{len(m)} = {100*n_flip/len(m):.0f}%")

# ---------------------------------------------------------------- T6
allr = full.merge(aud[["family_id", "position", "contaminated", "combined_sim", "severity"]],
                  on=["family_id", "position"])
allr = allr[allr.contaminated.astype(str) == "True"].copy()
allr["sim_prev"] = allr.apply(
    lambda r: ap.combined_similarity(r.full_orig[:80], r.full_new[:80]), axis=1)
allr["sev_prev"] = allr.sim_prev.map(bucket_independent)
rate = float((allr.sev_prev != allr.severity).mean())
trunc = float(((allr.full_orig.str.len() > 80) | (allr.full_new.str.len() > 80)).mean())
print(f"\n   Corpus-wide: previews change our own classifier's label on "
      f"{100*rate:.1f}% of all 3,577 rewritten rungs")
print(f"   ({100*trunc:.0f}% of them have at least one label longer than 80 chars)")
check("T6 the 39-item figure is not a fluke of the sample",
      abs(100 * rate - 23) < 10, f"corpus {100*rate:.1f}% vs sample 23%")

print("\nFAILED:", fails if fails else "none")
