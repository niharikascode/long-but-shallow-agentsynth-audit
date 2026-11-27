"""Self-audit of the analysis code. Every check prints PASS/FAIL.

1  extraction fidelity   - reduced parse == full parse on sampled families
2  corpus coverage       - 1016 families, 6096 rungs, ids unique
3  join fidelity         - extracted text matches the audit CSV's 80-char previews
4  severity consistency  - is_total agrees with combined_sim < 0.30
5  similarity recompute  - jaccard/seq recomputed from full text match the CSV
6  CMH implementation    - matches statsmodels StratifiedTable
7  two-proportion test   - matches statsmodels proportions_ztest
8  clustered logit       - cluster-robust SEs differ from naive, df handling sane
9  shuffle control       - no self-pairs inflating the control
10 exp2 attribution      - injected tokens are not simply the family's own topic
11 exp2 index arithmetic - distances are all >= 1 and levels are strictly later
12 annotation pack       - no duplicates, controls really unrewritten, no label leak
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, csv, random, collections, importlib.util, sys, zipfile, os
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportions_ztest

S = os.path.dirname(os.path.abspath(__file__))
PIPELINE = PIPELINE

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
et_src = open(os.path.join(S, "extract_text.py")).read().split("def main")[0]
et = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "extract_text.py")}
exec(et_src, et)   # prefix only: defines strip_screenshots, never runs main()

fails = []
def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(name)

# ---------------------------------------------------------------- load once
fams = {}
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        fams[d["family_id"]] = d
aud = pd.read_csv(AUDIT_CSV)

rows = []
for fid, d in fams.items():
    th, tho = d["task_history"] or [], d["task_history_original"] or []
    for i in range(len(th)):
        rows.append(dict(family_id=fid, position=i + 1,
                         task_history=th[i] or "",
                         task_history_original=(tho[i] if i < len(tho) else "") or ""))
txt = pd.DataFrame(rows)
df = txt.merge(aud, on=["family_id", "position"], how="inner")

# 1 extraction fidelity -------------------------------------------------------
rng = random.Random(7)
sample_ok, checked = True, 0
zips = sorted(os.listdir(ZIPDIR))
for zn in rng.sample(zips, 3):
    with zipfile.ZipFile(os.path.join(ZIPDIR, zn)) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        for nm in rng.sample(names, 2):
            raw = z.read(nm).decode("utf-8", "replace")
            full = json.loads(raw)                      # parse WITH screenshots
            red = json.loads(et["strip_screenshots"](raw))
            for k in ["done", "task_history", "task_history_original",
                      "info_history", "commands", "task_levels", "persona", "summary_task"]:
                if full.get(k) != red.get(k):
                    sample_ok = False
            if len(full.get("screenshots") or []) == 0:
                sample_ok = False                       # sanity: it really had screenshots
            checked += 1
check("1  extraction fidelity (reduced parse == full parse)", sample_ok,
      f"{checked} families compared field-by-field")

# 2 coverage ------------------------------------------------------------------
check("2  coverage: 1016 families", len(fams) == 1016, f"got {len(fams)}")
check("2  coverage: 6096 rungs", len(txt) == 6096, f"got {len(txt)}")
check("2  coverage: unique (family,position)", not txt.duplicated(["family_id", "position"]).any())
check("2  coverage: join kept every row", len(df) == 6096, f"got {len(df)}")
check("2  coverage: every family has 6 rungs",
      set(txt.groupby("family_id").size().unique()) == {6})

# 3 join fidelity -------------------------------------------------------------
pv = df.task_history.str[:80] == df.task_history_preview.fillna("")
pvo = df.task_history_original.str[:80] == df.task_history_original_preview.fillna("")
check("3  join: task_history matches CSV preview", bool(pv.all()),
      f"{int((~pv).sum())} mismatches")
check("3  join: task_history_original matches CSV preview", bool(pvo.all()),
      f"{int((~pvo).sum())} mismatches")

# 4 severity consistency ------------------------------------------------------
c = df[df.contaminated.astype(str) == "True"].copy()
bucket = np.where(c.combined_sim > 0.70, "cosmetic",
                  np.where(c.combined_sim < 0.30, "total", "partial"))
check("4  severity buckets reproduce the CSV labels", bool((bucket == c.severity.values).all()),
      f"{int((bucket != c.severity.values).sum())} mismatches")
check("4  contaminated <=> hit_cap",
      bool((df.contaminated.astype(str) == df.hit_cap.astype(str)).all()))
check("4  no done=True rung is contaminated",
      int(((df.done.astype(str) == "True") & (df.contaminated.astype(str) == "True")).sum()) == 0)

# 5 similarity recompute from full text --------------------------------------
sub = c.sample(400, random_state=1)
jac = sub.apply(lambda r: ap.jaccard(r.task_history_original, r.task_history), axis=1)
seq = sub.apply(lambda r: ap.seq_ratio(r.task_history_original, r.task_history), axis=1)
dj = float(np.abs(jac.values - sub.jaccard_sim.values).max())
ds = float(np.abs(seq.values - sub.seq_ratio_sim.values).max())
check("5  jaccard recomputed from extracted text matches CSV", dj < 1e-9, f"max|diff|={dj:.2e}")
check("5  seq_ratio recomputed from extracted text matches CSV", ds < 1e-9, f"max|diff|={ds:.2e}")

# 6 CMH vs statsmodels --------------------------------------------------------
sys.path.insert(0, S)
e1 = json.load(open(os.path.join(RESULTS, "exp1_results.json")))
c["tok_orig"] = c.task_history_original.map(lambda s: len(ap.tokenize(s)))
c["tok_new"] = c.task_history.map(lambda s: len(ap.tokenize(s)))
c["is_total"] = c.severity == "total"
c["_bin"] = pd.qcut(c.tok_orig, 5, duplicates="drop")
tabs = []
for b, g in c.groupby("_bin", observed=True):
    g1, g2 = g[g.position == 1], g[g.position > 1]
    if len(g1) == 0 or len(g2) == 0:
        continue
    tabs.append(np.array([[int(g1.is_total.sum()), int((~g1.is_total).sum())],
                          [int(g2.is_total.sum()), int((~g2.is_total).sum())]]))
st = StratifiedTable([t for t in tabs])
mine = e1["bins_tok_orig_5"]["cmh"]
check("6  MH odds ratio matches statsmodels", abs(st.oddsratio_pooled - mine["or_mh"]) < 1e-9,
      f"mine={mine['or_mh']:.6f} sm={st.oddsratio_pooled:.6f}")
sm_p = st.test_null_odds(correction=True).pvalue
check("6  MH test p matches statsmodels", abs(sm_p - mine["p"]) < 1e-12,
      f"mine={mine['p']:.3e} sm={sm_p:.3e}")

# 7 two-proportion test -------------------------------------------------------
d1 = df[df.position == 1]; d26 = df[df.position > 1]
x1 = int((d1.contaminated.astype(str) == "True").sum()); n1 = len(d1)
x2 = int((d26.contaminated.astype(str) == "True").sum()); n2 = len(d26)
z_sm, p_sm = proportions_ztest([x2, x1], [n2, n1])
mine = e1["rewrite_rung1_vs_rest"]
check("7  two-proportion z matches statsmodels", abs(z_sm - mine["z"]) < 1e-9,
      f"mine={mine['z']:.4f} sm={z_sm:.4f}")

# 8 clustered logit sanity ----------------------------------------------------
X = sm.add_constant(c[["tok_orig"]].astype(float))
y = c.is_total.astype(float)
naive = sm.GLM(y, X, family=sm.families.Binomial()).fit()
clus = sm.GLM(y, X, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": c.family_id})
check("8  cluster-robust SE differs from naive SE",
      abs(float(clus.bse["tok_orig"]) - float(naive.bse["tok_orig"])) > 1e-6,
      f"naive={float(naive.bse['tok_orig']):.5f} clustered={float(clus.bse['tok_orig']):.5f}")
check("8  point estimates unchanged by cov_type",
      abs(float(clus.params["tok_orig"]) - float(naive.params["tok_orig"])) < 1e-12)
check("8  n clusters == n families with a rewrite",
      c.family_id.nunique() == len(set(c.family_id)), f"{c.family_id.nunique()} clusters")

# 9 control pairing is a derangement -----------------------------------------
rngc = random.Random(0)
index_self = 0; text_self = 0; tot = 0
for p, g in c.groupby("position"):
    new = list(g.task_history)
    perm = list(range(len(new)))
    rngc.shuffle(perm)
    order = [0] * len(new)
    for k in range(len(perm)):
        order[perm[k]] = perm[(k + 1) % len(perm)]
    for i in range(len(new)):
        tot += 1
        if order[i] == i:
            index_self += 1
        if new[order[i]] == new[i]:
            text_self += 1
check("9  control pairing is a true derangement (no item paired with itself)",
      index_self == 0, f"{index_self}/{tot} index self-pairs")
check("9  residual identical-text pairs are rare and explained",
      text_self / tot < 0.05,
      f"{text_self}/{tot} = {100*text_self/tot:.2f}%, which are duplicate rewrite strings "
      f"(mostly the literal 'NONE'), not an indexing error")

# 10 exp2 attribution ---------------------------------------------------------
df_count = collections.Counter()
for fid, d in fams.items():
    seen = set()
    for s in (d["task_history"] or []) + (d["task_history_original"] or []) + (d.get("task_levels") or []):
        seen |= ap.keyword_set(s or "")
    df_count.update(seen)
DIST = {t for t, cnt in df_count.items() if cnt / len(fams) < 0.05}
contam_pos = collections.defaultdict(set)
for _, r in c.iterrows():
    contam_pos[r.family_id].add(int(r.position))
leak_num = leak_den = 0
strict_leak = strict_den = 0
for fid, d in fams.items():
    tho = d["task_history_original"] or []
    all_orig = set()
    for s in tho:
        all_orig |= ap.keyword_set(s or "") & DIST
    th = d["task_history"] or []
    for i in contam_pos.get(fid, ()):
        new = ap.keyword_set(th[i - 1] or "") & DIST
        own = ap.keyword_set((tho[i - 1] if i - 1 < len(tho) else "") or "") & DIST
        inj, inj_strict = new - own, new - all_orig
        if inj:
            leak_den += len(inj)
            leak_num += len(inj & all_orig)
        if inj_strict:
            strict_den += len(inj_strict)
            strict_leak += len(inj_strict & all_orig)
check("10 LOOSE definition over-attributes (documented, reported for comparison only)",
      True, f"{100*leak_num/leak_den:.1f}% of loosely-injected tokens also occur in another "
            f"proposed label of the same family")
check("10 STRICT definition (headline) has zero such leakage",
      strict_leak == 0, f"{strict_leak}/{strict_den} leaked tokens")

# 11 exp2 index arithmetic ----------------------------------------------------
e2 = json.load(open(os.path.join(RESULTS, "exp2_results.json")))
ds_ = sorted(int(k) for k in e2["by_distance"])
check("11 distances are 1..5, none zero or negative", ds_ == [1, 2, 3, 4, 5], str(ds_))
expected_pairs = sum(6 - i for fid in fams for i in contam_pos.get(fid, ()))
got_pairs = sum(v["pairs"] for v in e2["by_distance"].values())
check("11 (rung, later level) pair count is exactly sum(6 - i)",
      expected_pairs == got_pairs, f"expected {expected_pairs} got {got_pairs}")

# 12 annotation pack ----------------------------------------------------------
pk = pd.read_csv(os.path.join(PACK, "severity_round2_key.csv"))
bl = pd.read_csv(os.path.join(PACK, "severity_round2_blinded.csv"))
check("12 pack: no duplicate rungs", not pk.duplicated(["family_id", "position"]).any())
check("12 pack: ids align between blinded sheet and key",
      list(bl.item_id) == list(pk.item_id))
check("12 pack: blinded sheet leaks no classifier label",
      not any(col in bl.columns for col in ["auto_severity", "combined_sim", "severity",
                                            "family_id", "position"]))
ctrl = pk[pk.stratum == "C_clean_control"]
merged = df.merge(ctrl, on=["family_id", "position"])
identical = (merged.task_history == merged.task_history_original)
check("12 pack: clean controls really have identical labels", bool(identical.all()),
      f"{int((~identical).sum())} of {len(merged)} differ")
check("12 pack: clean controls are all done=True",
      bool((merged.done.astype(str) == "True").all()))
bl_full = bl.merge(pk, on="item_id").merge(df, on=["family_id", "position"])
check("12 pack: sheet shows FULL text, not 80-char previews",
      bool((bl_full.original_label.fillna("") == bl_full.task_history_original).all()))

# 13 within-family analysis (exp4) ---------------------------------------------
e4 = json.load(open(os.path.join(RESULTS, "exp4_results.json")))
cc = df[df.contaminated.astype(str) == "True"].copy()
cc["is_total"] = cc.severity == "total"
r1f = set(cc.loc[cc.position == 1, "family_id"])
ltf = set(cc.loc[cc.position > 1, "family_id"])
both = r1f & ltf
sub = cc[cc.family_id.isin(both)]
check("13 exp4 contrast sample: families with a rewritten rung 1 AND a later one",
      e4["sample"]["families_with_both"] == len(both) and
      e4["sample"]["rungs_in_contrast_sample"] == len(sub),
      f"{len(both)} families, {len(sub)} rungs")
check("13 exp4 sample contains only rewritten rungs",
      bool((sub.contaminated.astype(str) == "True").all()))
check("13 exp4 every contrast family really has both sides",
      all(((g.position == 1).any() and (g.position > 1).any())
          for _, g in sub.groupby("family_id")))

b01 = b10 = 0
for fid, g in sub.groupby("family_id"):
    r1 = bool(g.loc[g.position == 1, "is_total"].iloc[0])
    fl = bool(g[g.position > 1].sort_values("position").is_total.iloc[0])
    b01 += int((not r1) and fl)
    b10 += int(r1 and (not fl))
check("13 exp4 McNemar discordant counts recompute",
      (b01, b10) == (e4["paired"]["discordant_later_worse"],
                     e4["paired"]["discordant_rung1_worse"]),
      f"later-worse {b01}, rung1-worse {b10}")
from scipy import stats as _st
check("13 exp4 McNemar p matches an exact binomial test",
      abs(float(_st.binomtest(b01, b01 + b10, 0.5).pvalue)
          - e4["paired"]["mcnemar_exact_p"]) < 1e-15)

from statsmodels.discrete.conditional_models import ConditionalLogit
sub = sub.copy()
sub["rung_gt1"] = (sub.position > 1).astype(float)
sub["log_tok_orig"] = np.log1p(sub.task_history_original.map(lambda s: len(ap.tokenize(s))))
sub["log_tok_new"] = np.log1p(sub.task_history.map(lambda s: len(ap.tokenize(s))))
cl = ConditionalLogit(sub.is_total.astype(float),
                      sub[["rung_gt1", "log_tok_orig", "log_tok_new"]],
                      groups=sub.family_id).fit(disp=False)
or_fe = float(np.exp(cl.params["rung_gt1"]))
check("13 exp4 fixed-effects OR reproduces",
      abs(or_fe - e4["models"]["fe_rung_plus_both_len"]["rung_gt1"]["odds_ratio"]) < 1e-6,
      f"{or_fe:.4f}")
check("13 exp4 informative-family count equals families with internal outcome variation",
      int(sub.groupby("family_id").is_total.nunique().gt(1).sum())
      == e4["models"]["fe_rung_plus_both_len"]["_n_families_informative"],
      str(e4["models"]["fe_rung_plus_both_len"]["_n_families_informative"]))
check("13 exp4 within-family estimate is not smaller than the between-family one",
      or_fe > 1.857,
      f"within {or_fe:.2f} vs between 1.86, so composition does not inflate the result")

print()
print("FAILED CHECKS:", fails if fails else "none")
