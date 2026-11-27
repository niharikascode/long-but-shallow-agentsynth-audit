"""Independent recheck of experiment 4 (within-family analysis).

Not a re-run: each quantity is attacked with a DIFFERENT estimator or a
distribution-free test, and the comparisons the report makes are re-examined on
matched samples so they are apples-to-apples.

  R1  apples-to-apples: the between-family estimate on the SAME 448-family
      contrast sample, because the report compares 2.05 against 1.86 which was
      fitted on all 3,577 rewritten rungs
  R2  conditional logit vs two alternative fixed-effects estimators
      (unconditional dummy logit, within-transformed OLS)
  R3  the LPM coefficient against a demeaned within estimator
  R4  paired result under different choices of "the later rung"
      (first, last, random, family mean) plus Wilcoxon signed-rank
  R5  McNemar via statsmodels, exact and asymptotic
  R6  permutation test: shuffle rung positions WITHIN each family
  R7  influence: family-level bootstrap CI and leave-one-family-out range
  R8  convergence and separation sanity
  R9  selection check: how do the 448 contrast families differ from the rest?
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, importlib.util, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.contingency_tables import mcnemar
from scipy import stats

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)

e4 = json.load(open(os.path.join(RESULTS, "exp4_results.json")))
e1 = json.load(open(os.path.join(RESULTS, "exp1_results.json")))
fails = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


rows = []
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        for i in range(len(th)):
            rows.append(dict(family_id=d["family_id"], position=i + 1,
                             new=th[i] or "", orig=(tho[i] if i < len(tho) else "") or ""))
df = pd.DataFrame(rows).merge(
    pd.read_csv(AUDIT_CSV)[["family_id", "position", "contaminated", "severity",
                            "is_none_replacement", "combined_sim"]],
    on=["family_id", "position"], how="inner")
df["contaminated"] = df.contaminated.astype(str) == "True"
c = df[df.contaminated].copy()
c["is_total"] = c.severity == "total"
c["rung_gt1"] = (c.position > 1).astype(float)
c["log_tok_orig"] = np.log1p(c.orig.map(lambda s: len(ap.tokenize(s))))
c["log_tok_new"] = np.log1p(c.new.map(lambda s: len(ap.tokenize(s))))

r1f = set(c.loc[c.position == 1, "family_id"])
ltf = set(c.loc[c.position > 1, "family_id"])
sub = c[c.family_id.isin(r1f & ltf)].copy()
X = ["rung_gt1", "log_tok_orig", "log_tok_new"]
out = {}

# ---------------------------------------------------------------- R1
def pooled_logit(data):
    XX = sm.add_constant(data[X].astype(float), has_constant="add")
    r = sm.GLM(data.is_total.astype(float), XX, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": data.family_id})
    return float(np.exp(r.params["rung_gt1"])), float(r.pvalues["rung_gt1"])

or_between_all, _ = pooled_logit(c)
or_between_sub, p_between_sub = pooled_logit(sub)
fe = ConditionalLogit(sub.is_total.astype(float), sub[X], groups=sub.family_id).fit(disp=False)
or_fe = float(np.exp(fe.params["rung_gt1"]))
out["R1"] = dict(between_all_rewritten=or_between_all,
                 between_contrast_sample=or_between_sub,
                 within_family=or_fe, p_between_sub=p_between_sub)
print(f"\nR1  between (all 3,577 rungs)      OR {or_between_all:.3f}")
print(f"R1  between (448-family sample)    OR {or_between_sub:.3f}  p={p_between_sub:.2g}")
print(f"R1  within-family (same sample)    OR {or_fe:.3f}")
check("R1 the report's 1.86 is the all-rungs between-family estimate",
      abs(or_between_all - 1.857) < 5e-3, f"{or_between_all:.3f}")
check("R1 within-family exceeds the between-family estimate ON THE SAME SAMPLE",
      or_fe > or_between_sub,
      f"within {or_fe:.3f} vs between-on-same-sample {or_between_sub:.3f}")

# ---------------------------------------------------------------- R2
d = pd.get_dummies(sub.family_id.astype("category"), prefix="f", drop_first=True).astype(float)
XD = sm.add_constant(pd.concat([sub[X].astype(float), d], axis=1), has_constant="add")
dummy = sm.Logit(sub.is_total.astype(float), XD).fit(disp=False, method="bfgs", maxiter=500)
or_dummy = float(np.exp(dummy.params["rung_gt1"]))
out["R2"] = dict(conditional=or_fe, unconditional_dummy=or_dummy)
print(f"\nR2  conditional logit              OR {or_fe:.3f}")
print(f"R2  unconditional dummy logit      OR {or_dummy:.3f}  (expected to be inflated by the")
print( "    incidental-parameters problem; direction and significance are what matter)")
check("R2 dummy-variable logit agrees in sign and significance",
      or_dummy > 1 and float(dummy.pvalues["rung_gt1"]) < 0.001,
      f"OR {or_dummy:.2f}, p={float(dummy.pvalues['rung_gt1']):.2g}")

# ---------------------------------------------------------------- R3
g = sub.groupby("family_id")
dm = sub.copy()
for col in ["is_total"] + X:
    dm[col] = sub[col].astype(float) - g[col].transform("mean")
within = sm.OLS(dm.is_total, dm[X]).fit(cov_type="cluster",
                                        cov_kwds={"groups": sub.family_id})
lpm_rep = e4["lpm_family_fe"]["coef_rung_gt1"]
out["R3"] = dict(lpm_reported=lpm_rep, within_transformed=float(within.params["rung_gt1"]))
print(f"\nR3  LPM with family dummies        {100*lpm_rep:+.2f} pp (reported)")
print(f"R3  within-transformed OLS         {100*float(within.params['rung_gt1']):+.2f} pp")
check("R3 the two algebraically equivalent LPM routes agree",
      abs(float(within.params["rung_gt1"]) - lpm_rep) < 1e-9,
      f"difference {abs(float(within.params['rung_gt1']) - lpm_rep):.2e}")

# ---------------------------------------------------------------- R4
rng = np.random.default_rng(0)
recs = []
for fid, gg in sub.groupby("family_id"):
    r1 = bool(gg.loc[gg.position == 1, "is_total"].iloc[0])
    later = gg[gg.position > 1].sort_values("position")
    recs.append(dict(family_id=fid, r1=r1,
                     first=bool(later.is_total.iloc[0]),
                     last=bool(later.is_total.iloc[-1]),
                     rand=bool(later.is_total.iloc[rng.integers(len(later))]),
                     share=float(later.is_total.mean())))
P = pd.DataFrame(recs)
out["R4"] = {}
for choice in ["first", "last", "rand"]:
    b01 = int(((~P.r1) & P[choice]).sum()); b10 = int((P.r1 & (~P[choice])).sum())
    pv = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)
    out["R4"][choice] = dict(later_worse=b01, rung1_worse=b10, p=pv,
                             rate_r1=float(P.r1.mean()), rate_later=float(P[choice].mean()))
    print(f"\nR4  later rung = {choice:<5}  rung1 {100*P.r1.mean():.1f}% vs later "
          f"{100*P[choice].mean():.1f}%, discordant {b01}/{b10}, p={pv:.2g}")
wil = stats.wilcoxon(P.share - P.r1.astype(float), alternative="greater")
out["R4"]["wilcoxon_share_minus_r1"] = dict(stat=float(wil.statistic), p=float(wil.pvalue))
print(f"R4  Wilcoxon (family later-share minus rung-1) p={float(wil.pvalue):.2g}")
check("R4 the direction does not depend on which later rung is picked",
      all(out["R4"][ch]["later_worse"] > out["R4"][ch]["rung1_worse"] and
          out["R4"][ch]["p"] < 1e-6 for ch in ["first", "last", "rand"]))
check("R4 distribution-free Wilcoxon agrees", float(wil.pvalue) < 1e-6)

# ---------------------------------------------------------------- R5
b01 = int(((~P.r1) & P["first"]).sum()); b10 = int((P.r1 & (~P["first"])).sum())
tbl = [[int((P.r1 & P["first"]).sum()), b10], [b01, int(((~P.r1) & (~P["first"])).sum())]]
m_exact = mcnemar(tbl, exact=True)
m_chi = mcnemar(tbl, exact=False, correction=True)
out["R5"] = dict(exact_p=float(m_exact.pvalue), chi2_p=float(m_chi.pvalue),
                 reported_p=e4["paired"]["mcnemar_exact_p"])
print(f"\nR5  McNemar exact p {float(m_exact.pvalue):.3g} (reported {e4['paired']['mcnemar_exact_p']:.3g}), "
      f"chi2 p {float(m_chi.pvalue):.3g}")
check("R5 statsmodels exact McNemar matches the reported p",
      abs(float(m_exact.pvalue) - e4["paired"]["mcnemar_exact_p"]) < 1e-14)

# ---------------------------------------------------------------- R6
obs = P["first"].mean() - P.r1.mean()
perm = []
pos_by_fam = [gg.sort_values("position") for _, gg in sub.groupby("family_id")]
for _ in range(2000):
    diff = 0.0
    for gg in pos_by_fam:
        v = gg.is_total.to_numpy().astype(float)
        k = rng.permutation(len(v))            # shuffle which rung is "rung 1"
        diff += (v[k[1]] - v[k[0]])
    perm.append(diff / len(pos_by_fam))
perm = np.array(perm)
p_perm = float((perm >= obs).mean())
out["R6"] = dict(observed_gap_pp=100 * float(obs), perm_mean_pp=100 * float(perm.mean()),
                 perm_p=p_perm, n_perm=len(perm))
print(f"\nR6  observed gap {100*obs:+.1f} pp; permutation null mean {100*perm.mean():+.2f} pp, "
      f"p={p_perm:.4f} ({len(perm)} permutations)")
check("R6 permutation test rejects the null", p_perm < 0.001, f"p={p_perm}")

# ---------------------------------------------------------------- R7
fams = sub.family_id.unique()
boot = []
for _ in range(300):
    pick = rng.choice(fams, size=len(fams), replace=True)
    parts = [sub[sub.family_id == fid].assign(family_id=f"{fid}_{k}")
             for k, fid in enumerate(pick)]
    bs = pd.concat(parts, ignore_index=True)
    try:
        r = ConditionalLogit(bs.is_total.astype(float), bs[X], groups=bs.family_id).fit(disp=False)
        boot.append(float(np.exp(r.params["rung_gt1"])))
    except Exception:
        pass
boot = np.array(boot)
ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
out["R7"] = dict(bootstrap_median=float(np.median(boot)), bootstrap_ci=ci, n_boot=len(boot),
                 analytic_ci=e4["models"]["fe_rung_plus_both_len"]["rung_gt1"]["or_ci"])
print(f"\nR7  family bootstrap OR median {np.median(boot):.3f}, 95% CI "
      f"[{ci[0]:.3f}, {ci[1]:.3f}] over {len(boot)} resamples")
print(f"    analytic CI {out['R7']['analytic_ci']}")
check("R7 bootstrap CI excludes 1 and brackets the point estimate",
      ci[0] > 1 and ci[0] < or_fe < ci[1], f"[{ci[0]:.2f}, {ci[1]:.2f}] vs {or_fe:.2f}")

# ---------------------------------------------------------------- R8
out["R8"] = dict(converged=bool(getattr(fe, "converged", True)),
                 se=float(fe.bse["rung_gt1"]),
                 n_informative=int(sub.groupby("family_id").is_total.nunique().gt(1).sum()))
check("R8 the conditional model converged with a finite, sane SE",
      out["R8"]["converged"] and 0 < out["R8"]["se"] < 1,
      f"se={out['R8']['se']:.4f}, informative families={out['R8']['n_informative']}")

# ---------------------------------------------------------------- R9
inside = c[c.family_id.isin(r1f & ltf)]
outside = c[~c.family_id.isin(r1f & ltf)]
out["R9"] = dict(
    n_families_inside=int(inside.family_id.nunique()),
    n_families_outside=int(outside.family_id.nunique()),
    total_share_inside=float(inside.is_total.mean()),
    total_share_outside=float(outside.is_total.mean()),
    rewrites_per_family_inside=float(inside.groupby("family_id").size().mean()),
    rewrites_per_family_outside=float(outside.groupby("family_id").size().mean()))
print(f"\nR9  contrast families: {out['R9']['n_families_inside']}, "
      f"TOTAL share {100*out['R9']['total_share_inside']:.1f}%, "
      f"{out['R9']['rewrites_per_family_inside']:.1f} rewrites/family")
print(f"    other families:   {out['R9']['n_families_outside']}, "
      f"TOTAL share {100*out['R9']['total_share_outside']:.1f}%, "
      f"{out['R9']['rewrites_per_family_outside']:.1f} rewrites/family")
print("    (the contrast sample requires a rewritten rung 1, so it over-represents")
print("     failure-prone families; this is a scope limit on S3.6, stated in the report)")

with open(os.path.join(RESULTS, "exp4_recheck.json"), "w") as f:
    json.dump(out, f, indent=1)
print("\nFAILED:", fails if fails else "none")
