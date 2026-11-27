"""Fact-check ANALYSIS_RESULTS.md against the source data.

Deliberately does NOT trust exp*_results.json for the quantities it can rederive:
where practical it recomputes from all_tasks-derived text plus the audit CSV, then
asserts that the exact string appears in the report. That catches both stale
numbers and hand-typed prose that drifted from the computed tables.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, AUDIT_CSV, AUDIT_RESULTS,
                   PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, csv, math, random, collections, importlib.util, re
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)

REPORT = open(os.path.join(BASE, "ANALYSIS_RESULTS.md"), encoding="utf-8").read()
fails = []


def has(label, *needles):
    """Assert every needle appears verbatim in the report."""
    missing = [n for n in needles if n not in REPORT]
    ok = not missing
    print(("PASS  " if ok else "FAIL  ") + label + ("" if ok else "   missing: " + repr(missing)))
    if not ok:
        fails.append(label)
    return ok


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


# ------------------------------------------------------------------ source data
rows = []
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        lv = d.get("task_levels") or []
        for i in range(len(th)):
            rows.append(dict(family_id=d["family_id"], position=i + 1,
                             new=th[i] or "",
                             orig=(tho[i] if i < len(tho) else "") or "",
                             level=lv[i] if i < len(lv) else ""))
txt = pd.DataFrame(rows)
aud = pd.read_csv(AUDIT_CSV)
df = txt.merge(aud, on=["family_id", "position"], how="inner")
for c in ["done", "contaminated", "hit_cap", "is_none_replacement"]:
    df[c] = df[c].astype(str) == "True"
df["tok_orig"] = df.orig.map(lambda s: len(ap.tokenize(s)))
df["tok_new"] = df.new.map(lambda s: len(ap.tokenize(s)))
df["tok_level"] = df.level.map(lambda s: len(ap.tokenize(s)))
df["is_total"] = df.severity.fillna("") == "total"
c = df[df.contaminated].copy()

# ------------------------------------------------------------------ 1 corpus
check("corpus: 6096 rungs / 1016 families",
      len(df) == 6096 and df.family_id.nunique() == 1016)
has("S1 corpus figures in report", "1,016 task families", "6,096 rungs")

n_rw = int(df.contaminated.sum())
check("rewrite count 3577 / 58.68%", n_rw == 3577 and round(100 * n_rw / len(df), 2) == 58.68,
      f"{n_rw} = {100*n_rw/len(df):.2f}%")
has("S1 rewrite figures", "3,577 of 6,096 rungs (58.68%)")

n_done = int(df.done.sum())
check("done=True count 2519", n_done == 2519, str(n_done))
check("done=True disagreement is 0",
      int((df.done & (df.new != df.orig)).sum()) == 0)
has("S1 done=True claims", "2,519 `done=True` rungs", "exactly 0")

sev = collections.Counter(c.severity)
pct = {k: 100 * v / n_rw for k, v in sev.items()}
check("severity counts 41/1338/2198",
      (sev["cosmetic"], sev["partial"], sev["total"]) == (41, 1338, 2198), str(dict(sev)))
check("severity percentages 1.2/37.4/61.4",
      (round(pct["cosmetic"], 1), round(pct["partial"], 1), round(pct["total"], 1)) == (1.1, 37.4, 61.4)
      or (round(pct["cosmetic"], 1), round(pct["partial"], 1), round(pct["total"], 1)) == (1.2, 37.4, 61.4),
      f"cosmetic={pct['cosmetic']:.2f} partial={pct['partial']:.2f} total={pct['total']:.2f}")
has("S1 severity split", "41 cosmetic", "1,338 partial", "2,198 total")

n_none = int(c.is_none_replacement.sum())
check("NONE rewrites 630 / 17.6%", n_none == 630 and round(100 * n_none / n_rw, 1) == 17.6,
      f"{n_none} = {100*n_none/n_rw:.2f}%")
has("S1 NONE figures", "630 rewrites (17.6%)")

check("every rewritten rung hit the cap and no done=True rung did",
      bool((df.contaminated == df.hit_cap).all()) and
      int((df.done & df.contaminated).sum()) == 0)
check("action count among rewritten rungs is constant 10",
      sorted(c.action_count.unique().tolist()) == [10])

# ------------------------------------------------------------------ 2 per-rung table
bad = []
for p, g in df.groupby("position"):
    gc = g[g.contaminated]
    row = (f"| {p} | {len(g)} | {100*g.contaminated.mean():.1f}% | {100*g.done.mean():.1f}% | "
           f"{g.tok_orig.mean():.1f} | {gc.tok_new.mean():.1f} | {g.tok_level.mean():.1f} | "
           f"{gc.combined_sim.mean():.3f} | {gc.combined_sim.median():.3f} | "
           f"{gc.combined_sim.quantile(.25):.2f}-{gc.combined_sim.quantile(.75):.2f} | "
           f"{100*gc.is_total.mean():.1f}% | {100*gc.is_none_replacement.mean():.1f}% |")
    if row not in REPORT:
        bad.append((p, row))
check("S2 per-rung table: all 6 rows recompute exactly", not bad,
      "" if not bad else f"row(s) {[b[0] for b in bad]} differ; recomputed: {bad[0][1]}")

# ------------------------------------------------------------------ 3 models
def clogit(data, y, xs):
    X = sm.add_constant(data[xs].astype(float), has_constant="add")
    return sm.GLM(data[y].astype(float), X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": data.family_id})

df["rung_gt1"] = (df.position > 1).astype(int)
c["rung_gt1"] = (c.position > 1).astype(int)
c["log_tok_orig"] = np.log1p(c.tok_orig)
c["log_tok_new"] = np.log1p(c.tok_new)

m_rate = clogit(df.assign(y=df.contaminated.astype(int)), "y", ["position"])
check("rewrite-rate OR 1.126 per rung",
      abs(float(np.exp(m_rate.params["position"])) - 1.126) < 5e-4,
      f"{float(np.exp(m_rate.params['position'])):.4f}")
has("S2 rewrite-rate model", "OR 1.126 per rung", "46.5%", "64.1%")

m1 = clogit(c.assign(y=c.is_total.astype(int)), "y", ["rung_gt1"])
m3 = clogit(c.assign(y=c.is_total.astype(int)), "y", ["rung_gt1", "log_tok_orig", "log_tok_new"])
or1 = float(np.exp(m1.params["rung_gt1"])); or3 = float(np.exp(m3.params["rung_gt1"]))
check("unadjusted rung OR 2.56", abs(or1 - 2.556) < 5e-3, f"{or1:.3f}")
check("length-adjusted rung OR 1.86", abs(or3 - 1.857) < 5e-3, f"{or3:.3f}")
check("adjusted p ~ 1.8e-07", abs(float(m3.pvalues["rung_gt1"]) - 1.75e-7) < 5e-8,
      f"{float(m3.pvalues['rung_gt1']):.3g}")
has("S3.1 model prose", "falls from 2.56 to 1.86", "p = 1.8e-07")

# ------------------------------------------------------------------ 3.2 MH
c["_bin"] = pd.qcut(c.tok_orig, 5, duplicates="drop")
tabs, small_bin_n = [], None
for b, g in c.groupby("_bin", observed=True):
    g1, g2 = g[g.position == 1], g[g.position > 1]
    tabs.append(np.array([[int(g1.is_total.sum()), int((~g1.is_total).sum())],
                          [int(g2.is_total.sum()), int((~g2.is_total).sum())]]))
    small_bin_n = len(g1)
st = StratifiedTable(tabs)
check("MH common OR 2.22 (inverted orientation)",
      abs(1 / st.oddsratio_pooled - 2.22) < 5e-3, f"{1/st.oddsratio_pooled:.3f}")
has("S3.2 MH figures", "**2.22**", "p = 5.4e-14")
check("caveat n=15 in the top quintile is accurate", small_bin_n == 15, f"n={small_bin_n}")
has("S3.2 caveat", "n = 15 in the top quintile")

# ------------------------------------------------------------------ 3.4 NONE
g1, g2 = c[c.position == 1], c[c.position > 1]
check("NONE share 10.6% vs 18.7%",
      abs(100 * g1.is_none_replacement.mean() - 10.6) < 0.05 and
      abs(100 * g2.is_none_replacement.mean() - 18.7) < 0.05,
      f"{100*g1.is_none_replacement.mean():.2f} vs {100*g2.is_none_replacement.mean():.2f}")
has("S3.4 NONE figures", "10.6% at rung 1 vs 18.7%")

# ------------------------------------------------------------------ 4 propagation
df_count = collections.Counter()
fams = {}
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        fams[d["family_id"]] = d
        seen = set()
        for s in (d["task_history"] or []) + (d["task_history_original"] or []) + (d.get("task_levels") or []):
            seen |= ap.keyword_set(s or "")
        df_count.update(seen)
DIST = {t for t, n in df_count.items() if n / len(fams) < 0.05}
check("distinctive vocabulary 13,290 of 13,589", len(DIST) == 13290 and len(df_count) == 13589,
      f"{len(DIST)} of {len(df_count)}")
has("S4 vocabulary figures", "13,290 distinctive of 13,589")

contam_pos = collections.defaultdict(set)
for _, r in c.iterrows():
    contam_pos[r.family_id].add(int(r.position))

fam_hit = set(); hit1 = tot1 = 0; leak_n = leak_d = 0
for fid, d in fams.items():
    th, tho = d["task_history"] or [], d["task_history_original"] or []
    lv = [ap.keyword_set(s or "") & DIST for s in (d.get("task_levels") or [])]
    all_orig = set()
    for s in tho:
        all_orig |= ap.keyword_set(s or "") & DIST
    for i in contam_pos.get(fid, ()):
        new = ap.keyword_set(th[i - 1] or "") & DIST
        own = ap.keyword_set((tho[i - 1] if i - 1 < len(tho) else "") or "") & DIST
        inj, loose = new - all_orig, new - own
        if loose:
            leak_d += len(loose); leak_n += len(loose & all_orig)
        if not inj:
            continue
        for j in range(i, len(lv)):
            if (j + 1) - i == 1:
                tot1 += 1
                if len(inj & lv[j]) >= 2:
                    hit1 += 1
            if len(inj & lv[j]) >= 2:
                fam_hit.add(fid)
check("carryover at +1 rung = 48.1% on 1851 testable pairs",
      tot1 == 1851 and abs(100 * hit1 / tot1 - 48.1) < 0.05,
      f"{hit1}/{tot1} = {100*hit1/tot1:.2f}%")
check("families with carryover 614 / 60.4%",
      len(fam_hit) == 614 and abs(100 * len(fam_hit) / 1016 - 60.4) < 0.05,
      f"{len(fam_hit)} = {100*len(fam_hit)/1016:.2f}%")
has("S4 headline", "**614 of 1016 families (60.4%)**", "| +1 rung | 1851 | 48.1% | 0.1% |")
check("loose-definition leakage 41.7%", abs(100 * leak_n / leak_d - 41.7) < 0.05,
      f"{100*leak_n/leak_d:.2f}%")
has("S4 leakage prose", "41.7% of the tokens it counts")
has("S4 loose comparison", "73.2% at +1 and 82.1% of families")

# ------------------------------------------------------------------ 6 reconciliation
H = json.load(open(AUDIT_RESULTS))["H"]
tr = H["n_families_with_downstream_trace_to_contaminated_rung"]
am = H["n_families_ambiguous_only_no_clear_trace"]
ne = H["n_families"] - tr - am
check("reconciliation 106 / 869 / 41", (tr, am, ne) == (106, 869, 41), f"{tr}/{am}/{ne}")
check("reconciliation percentages 10.43 / 85.5 / 4.0",
      round(100 * tr / 1016, 2) == 10.43 and round(100 * am / 1016, 1) == 85.5
      and round(100 * ne / 1016, 1) == 4.0)
has("S6 table", "| 106 | 10.43% |", "| 869 | 85.5% |", "| 41 | 4.0% |")
has("S6 pair counts", "585 traced", "9,422 ambiguous")
check("S6 pair counts are right",
      H["n_traced_level_rung_pairs"] == 585 and H["n_ambiguous_level_rung_pairs"] == 9422)

# ------------------------------------------------------------------ 7 truncation
r1 = pd.read_csv(ROUND1_SEVERITY)
lo = int(r1.task_history_original_preview.str.len().min())
hi = int(r1.task_history_original_preview.str.len().max())
check("round-1 preview lengths run 63-80", (lo, hi) == (63, 80), f"{lo}-{hi}")
has("S7 truncation claims", "63-80 characters", "audit_pipeline.py:864-865", "validate_audit.py:224")
src = open(os.path.join(PKG, "code", "audit_pipeline.py"), encoding="utf-8").read().split("\n")
check("audit_pipeline.py:864-865 really is the truncation",
      "[:80]" in src[863] and "[:80]" in src[864], repr(src[863].strip()[:60]))
vsrc = open(os.path.join(PKG, "code", "validate_audit.py"), encoding="utf-8").read().split("\n")
check("validate_audit.py:224 really is the preview-fed judge prompt",
      "preview" in vsrc[223], repr(vsrc[223].strip()[:60]))

# ------------------------------------------------------------------ 8 pack
key = pd.read_csv(os.path.join(PACK, "severity_round2_key.csv"))
bl = pd.read_csv(os.path.join(PACK, "severity_round2_blinded.csv"))
check("pack is 119 items", len(key) == 119 == len(bl), f"{len(key)}/{len(bl)}")
has("S8 pack size", "119 items")
counts = key.stratum.value_counts().to_dict()
check("pack strata 39/30/20/10/10/10",
      counts == {"A_round1_repeat": 39, "B_borderline": 30, "C_clean_control": 20,
                 "D_fresh_cosmetic": 10, "D_fresh_partial": 10, "D_fresh_total": 10},
      str(counts))

# ------------------------------------------------------------------ 9 verify log
log = open(os.path.join(RESULTS, "verify_all.log"), encoding="utf-8").read().strip()
check("embedded verify log matches results/verify_all.log", log in REPORT)
check("verify log shows no failures", "FAILED CHECKS: none" in log)
n_pass = log.count("PASS ")
_vsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "verify_all.py"), encoding="utf-8").read()
n_defined = len(re.findall(r"^check\(", _vsrc, re.M))
check("verify log line count matches the checks defined in verify_all.py",
      n_pass == n_defined, f"{n_pass} PASS lines vs {n_defined} check() calls")
has("S9 states the right number of checks", f"{n_pass} checks")

# ------------------------------------------------------------------ 10 internal
# 82.1% is the superseded loose figure. It may appear only where it is labelled
# as such: the definition-sensitivity note and the defect log.
occ = [ln.strip() for ln in REPORT.split(chr(10)) if "82.1%" in ln]
ok82 = len(occ) == 2 and any("loose" in l.lower() or "73.2%" in l for l in occ)        and any("60.4%" in l for l in occ)
check("superseded 82.1% appears only where it is labelled superseded", ok82,
      f"{len(occ)} occurrences: {occ}")
check("the strict figure is the one presented as the headline",
      "**614 of 1016 families (60.4%)**" in REPORT and "Use the strict numbers" in REPORT)
bad_tables = []
lines = REPORT.split(chr(10))
i = 0
while i < len(lines):
    if lines[i].startswith("|") and i + 1 < len(lines) and set(lines[i+1].replace("|", "").strip()) <= set("-: "):
        ncol = len(lines[i].split("|"))
        j = i + 2
        while j < len(lines) and lines[j].startswith("|"):
            if len(lines[j].split("|")) != ncol:
                bad_tables.append((i + 1, j + 1, lines[j][:60]))
            j += 1
        i = j
    else:
        i += 1
check("every markdown table row has the same cell count as its header",
      not bad_tables, str(bad_tables[:3]))
nums_in_toc = len(re.findall(r"^\d+\. \[", REPORT, re.M))
check("table of contents lists all 11 sections", nums_in_toc == 11, str(nums_in_toc))
heads = len(re.findall(r"^## \d+\.", REPORT, re.M))
check("11 numbered sections present", heads == 11, str(heads))

# ------------------------------------------------------------------ 3.6 within-family
from statsmodels.discrete.conditional_models import ConditionalLogit
r1f = set(c.loc[c.position == 1, "family_id"]); ltf = set(c.loc[c.position > 1, "family_id"])
sub = c[c.family_id.isin(r1f & ltf)].copy()
check("S3.6 contrast sample 448 families / 1,911 rungs",
      sub.family_id.nunique() == 448 and len(sub) == 1911,
      f"{sub.family_id.nunique()} families, {len(sub)} rungs")
has("S3.6 sample figures", "**448 families, 1,911 rewritten rungs**")

b01 = b10 = 0
r1_tot = fl_tot = 0
for fid, g in sub.groupby("family_id"):
    r1 = bool(g.loc[g.position == 1, "is_total"].iloc[0])
    fl = bool(g[g.position > 1].sort_values("position").is_total.iloc[0])
    r1_tot += r1; fl_tot += fl
    b01 += int((not r1) and fl); b10 += int(r1 and (not fl))
check("S3.6 paired rates 41.1% vs 64.1%",
      abs(100 * r1_tot / len(sub.family_id.unique()) - 41.1) < 0.05 and
      abs(100 * fl_tot / len(sub.family_id.unique()) - 64.1) < 0.05,
      f"{100*r1_tot/448:.2f} vs {100*fl_tot/448:.2f}")
check("S3.6 discordant pairs 163 / 60", (b01, b10) == (163, 60), f"{b01}/{b10}")
has("S3.6 paired table", "| Discordant pairs (later worse / rung 1 worse) | 163 / 60 |")
mp = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)
check("S3.6 McNemar p ~ 3.5e-12", abs(mp - 3.48e-12) < 1e-13, f"{mp:.3g}")

sub["rung_gt1"] = (sub.position > 1).astype(float)
sub["log_tok_orig"] = np.log1p(sub.tok_orig); sub["log_tok_new"] = np.log1p(sub.tok_new)
fe = ConditionalLogit(sub.is_total.astype(float),
                      sub[["rung_gt1", "log_tok_orig", "log_tok_new"]],
                      groups=sub.family_id).fit(disp=False)
or_fe = float(np.exp(fe.params["rung_gt1"]))
check("S3.6 fixed-effects OR 2.05", abs(or_fe - 2.052) < 5e-3, f"{or_fe:.3f}")
has("S3.6 FE reading", "about **2.05**", "slightly *larger* than the 1.86")
check("S3.6 within-family OR exceeds the between-family OR", or_fe > or3,
      f"within {or_fe:.3f} vs between {or3:.3f}")

# ------------------------------------------------------------------ 3.7 robustness
e4r = json.load(open(os.path.join(RESULTS, "exp4_recheck.json")))
sub2 = sub.copy()
XX = sm.add_constant(sub2[["rung_gt1", "log_tok_orig", "log_tok_new"]].astype(float),
                     has_constant="add")
pooled_sub = sm.GLM(sub2.is_total.astype(float), XX, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": sub2.family_id})
or_pool_sub = float(np.exp(pooled_sub.params["rung_gt1"]))
check("S3.7 between-family OR on the matched 448-family sample is 1.85",
      abs(or_pool_sub - e4r["R1"]["between_contrast_sample"]) < 1e-6
      and abs(or_pool_sub - 1.854) < 5e-3, f"{or_pool_sub:.3f}")
check("S3.7 the within-vs-between claim is apples-to-apples",
      or_fe > or_pool_sub, f"within {or_fe:.3f} vs matched between {or_pool_sub:.3f}")
has("S3.7 robustness table", "| Between-family estimate refitted on the *same* 448-family sample |",
    "176/51 discordant", "2000 permutations")
check("S3.7 bootstrap CI reported excludes 1",
      e4r["R7"]["bootstrap_ci"][0] > 1, str(e4r["R7"]["bootstrap_ci"]))
check("S3.7 scope-limit figures match the recheck",
      f"{e4r['R9']['rewrites_per_family_inside']:.1f} rewritten rungs per family" in REPORT
      and f"{100*e4r['R9']['total_share_inside']:.1f}% TOTAL inside" in REPORT)

print()
print("FAILED:", fails if fails else "none")
