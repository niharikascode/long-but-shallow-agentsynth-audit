"""Experiment 2b: for downstream levels that carry a contaminated rung's
injected content, does the ORIGINAL (intended) content survive alongside it?

Three outcomes per (contaminated rung i, later level j) pair:
  rewrite_only  - injected content present, intended content absent  (displacement)
  both          - both present                                       (accretion)
  intended_only - intended present, injected absent
  neither       - uninformative
All token sets restricted to distinctive keywords (document frequency < 5%).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, csv, collections, importlib.util
import numpy as np

DF_CUTOFF, K = 0.05, 2

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)

fams = {}
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        fams[d["family_id"]] = d

contam = collections.defaultdict(set)
with open(AUDIT_CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["contaminated"] == "True":
            contam[int(r["family_id"])].add(int(r["position"]))

df_count = collections.Counter()
for fid, d in fams.items():
    seen = set()
    for s in (d["task_history"] or []) + (d["task_history_original"] or []) + (d.get("task_levels") or []):
        seen |= ap.keyword_set(s or "")
    df_count.update(seen)
n_fam = len(fams)
DIST = {t for t, c in df_count.items() if c / n_fam < DF_CUTOFF}

by_d = collections.defaultdict(collections.Counter)
fam_disp = collections.defaultdict(bool)
examples = []

for fid, d in fams.items():
    th, tho = d["task_history"] or [], d["task_history_original"] or []
    lv = [ap.keyword_set(s or "") & DIST for s in (d.get("task_levels") or [])]
    all_orig = set()
    for s in tho:
        all_orig |= ap.keyword_set(s or "") & DIST
    for i in sorted(contam.get(fid, ())):
        new = ap.keyword_set(th[i - 1] or "") & DIST
        orig = ap.keyword_set((tho[i - 1] if i - 1 < len(tho) else "") or "") & DIST
        # strict: content absent from EVERY proposed label in the family, so it
        # cannot be the family's own topic vocabulary resurfacing
        inj = new - all_orig
        if not inj or not orig:
            continue                       # need both sides testable
        for j in range(i, len(lv)):
            dist = (j + 1) - i
            hi = len(inj & lv[j]) >= K
            ho = len(orig & lv[j]) >= K
            key = ("rewrite_only" if (hi and not ho) else
                   "both" if (hi and ho) else
                   "intended_only" if ho else "neither")
            by_d[dist][key] += 1
            if key == "rewrite_only":
                fam_disp[fid] = True
                if len(examples) < 30 and dist >= 2:
                    examples.append(dict(family=fid, rung=i, level=j + 1, distance=dist,
                                         injected_seen=sorted(inj & lv[j])[:8],
                                         intended_missing=sorted(orig)[:8]))

out = {"params": dict(df_cutoff=DF_CUTOFF, k_hits=K, n_distinctive=len(DIST)),
       "by_distance": {}}
for dist in sorted(by_d):
    c = by_d[dist]
    n = sum(c.values())
    out["by_distance"][str(dist)] = dict(
        n=n, **{k: c[k] for k in ["rewrite_only", "both", "intended_only", "neither"]},
        rewrite_only_pct=100 * c["rewrite_only"] / n,
        both_pct=100 * c["both"] / n,
        intended_only_pct=100 * c["intended_only"] / n,
        neither_pct=100 * c["neither"] / n)
out["families_with_displacement"] = dict(n=int(sum(fam_disp.values())), of=n_fam,
                                         pct=100 * sum(fam_disp.values()) / n_fam)

with open(os.path.join(RESULTS, "exp2b_results.json"), "w") as f:
    json.dump(out, f, indent=1)
with open(os.path.join(RESULTS, "exp2b_examples.json"), "w") as f:
    json.dump(examples, f, indent=1)

print(f"{'dist':>5} {'n':>6} {'rewrite_only':>13} {'both':>8} {'intended_only':>14} {'neither':>9}")
for k, v in out["by_distance"].items():
    print(f"{k:>5} {v['n']:>6} {v['rewrite_only_pct']:>12.1f}% {v['both_pct']:>7.1f}% "
          f"{v['intended_only_pct']:>13.1f}% {v['neither_pct']:>8.1f}%")
print(json.dumps(out["families_with_displacement"], indent=1))
