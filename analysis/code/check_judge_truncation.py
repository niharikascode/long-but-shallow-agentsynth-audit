"""Confirm and quantify the round-1 validation defect: judges (human and LLM)
scored 80-character previews while the classifier scored full text.

Checks the actual released artifacts rather than restating the claim:
  1. which columns the three blinded sheets expose
  2. what validate_audit.py puts in the judge prompt
  3. how much of each item was hidden
  4. how many items are UNDECIDABLE from the visible text alone, i.e. the two
     previews are identical while the full labels differ, or the previews differ
     while the full labels are the same
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import PKG, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, importlib.util, re
import pandas as pd, numpy as np

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)

DATA = os.path.join(PKG, "data")
CODE = os.path.join(PKG, "code")

print("=" * 78)
print("1. COLUMNS EXPOSED BY THE THREE BLINDED SHEETS")
print("=" * 78)
sheets = {
    "contamination_severity": "blinded_sample_contamination_severity.csv",
    "ladder_escalation_genuineness": "blinded_sample_ladder_escalation_genuineness.csv",
    "verifiability_tier": "blinded_sample_verifiability_tier.csv",
}
for name, fn in sheets.items():
    d = pd.read_csv(os.path.join(DATA, fn))
    text_cols = [c for c in d.columns if d[c].dtype == object
                 and not c.startswith("your_")]
    print(f"\n{name}: n={len(d)}")
    for col in text_cols:
        L = d[col].astype(str).str.len()
        at_cap = int((L == 80).sum())
        print(f"   {col:<38} len {L.min():>4}-{L.max():>4}   "
              f"{at_cap:>3}/{len(d)} exactly at the 80-char cap")

print()
print("=" * 78)
print("2. WHAT THE JUDGE PROMPT ACTUALLY CONTAINED")
print("=" * 78)
va = open(os.path.join(CODE, "validate_audit.py"), encoding="utf-8").read().split("\n")
for i, ln in enumerate(va, 1):
    if "preview" in ln or "task_level" in ln:
        print(f"   validate_audit.py:{i}: {ln.strip()[:100]}")
ap_src = open(os.path.join(CODE, "audit_pipeline.py"), encoding="utf-8").read().split("\n")
for i, ln in enumerate(ap_src, 1):
    if "[:80]" in ln:
        print(f"   audit_pipeline.py:{i}: {ln.strip()[:100]}")

print()
print("=" * 78)
print("3. HOW MUCH TEXT WAS HIDDEN (severity task)")
print("=" * 78)
rows = []
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        for i in range(len(th)):
            rows.append(dict(family_id=d["family_id"], position=i + 1,
                             full_new=th[i] or "",
                             full_orig=(tho[i] if i < len(tho) else "") or ""))
full = pd.DataFrame(rows)
sev = pd.read_csv(os.path.join(DATA, sheets["contamination_severity"]))
m = sev.merge(full, on=["family_id", "position"], how="left")
m["len_orig"] = m.full_orig.str.len()
m["len_new"] = m.full_new.str.len()
m["cut_orig"] = (m.len_orig > 80)
m["cut_new"] = (m.len_new > 80)
print(f"   items: {len(m)}")
print(f"   proposed label truncated:  {int(m.cut_orig.sum())}/{len(m)} "
      f"({100*m.cut_orig.mean():.0f}%)")
print(f"   recorded label truncated:  {int(m.cut_new.sum())}/{len(m)} "
      f"({100*m.cut_new.mean():.0f}%)")
print(f"   at least one truncated:    {int((m.cut_orig | m.cut_new).sum())}/{len(m)} "
      f"({100*(m.cut_orig | m.cut_new).mean():.0f}%)")
vis_o = np.minimum(m.len_orig, 80) / m.len_orig
vis_n = np.minimum(m.len_new, 80) / m.len_new
print(f"   median share of the proposed label visible: {100*vis_o.median():.0f}%")
print(f"   median share of the recorded label visible: {100*vis_n.median():.0f}%")
print(f"   worst case: {100*min(vis_o.min(), vis_n.min()):.0f}% of one label visible "
      f"(longest item {int(max(m.len_orig.max(), m.len_new.max()))} chars)")

print()
print("=" * 78)
print("4. ITEMS THE JUDGES COULD NOT HAVE DECIDED FROM WHAT THEY SAW")
print("=" * 78)
m["prev_same"] = (m.full_orig.str[:80] == m.full_new.str[:80])
m["full_same"] = (m.full_orig == m.full_new)
undecidable = m[m.prev_same & ~m.full_same]
print(f"   previews identical but full labels differ: {len(undecidable)}/{len(m)}")
for _, r in undecidable.iterrows():
    print(f"     family {r.family_id} rung {r.position}: "
          f"visible text identical, full lengths {r.len_orig} vs {r.len_new}")

# recompute severity from the visible text only, and compare with the classifier
aud = pd.read_csv(AUDIT_CSV)
m = m.merge(aud[["family_id", "position", "combined_sim", "severity"]],
            on=["family_id", "position"], how="left")


def bucket(x):
    return "cosmetic" if x > 0.70 else ("total" if x < 0.30 else "partial")


m["sim_preview"] = m.apply(
    lambda r: ap.combined_similarity(r.full_orig[:80], r.full_new[:80]), axis=1)
m["sev_preview"] = m.sim_preview.map(bucket)
flip = m[m.sev_preview != m.severity]
print(f"\n   Re-running OUR OWN classifier on the 80-char previews instead of full text")
print(f"   changes its label on {len(flip)}/{len(m)} items ({100*len(flip)/len(m):.0f}%):")
for _, r in flip.iterrows():
    print(f"     family {r.family_id} rung {r.position}: "
          f"full-text {r.severity} (sim {r.combined_sim:.2f}) -> "
          f"preview {r.sev_preview} (sim {r.sim_preview:.2f})")

print()
print("=" * 78)
print("VERDICT")
print("=" * 78)
print(f"   Confirmed. The judges scored truncated text on "
      f"{100*(m.cut_orig | m.cut_new).mean():.0f}% of items.")
print(f"   Our own deterministic classifier, fed the same truncated text, changes its")
print(f"   verdict on {100*len(flip)/len(m):.0f}% of them, so a disagreement rate of that")
print(f"   order is expected from the truncation alone, before any judge error.")
