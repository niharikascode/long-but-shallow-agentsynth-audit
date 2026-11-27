"""Experiment 4: within-family selection analysis.

The concern is composition: later rungs might simply come from different or
harder families or applications. A family fixed effect removes every
time-invariant family trait (application, persona, topic, seed screenshot) by
construction, because the comparison is then only between rungs of the SAME
family.

Analyses, all on rewritten (budget-exhausted) rungs only:

  A. Sample construction: families with a rewritten rung 1 AND at least one
     rewritten later rung, so each family contributes an internal contrast.
  B. Paired within-family comparison plus an exact McNemar test on the
     discordant families.
  C. Conditional (fixed-effects) logistic regression of TOTAL on rung>1, with
     and without length controls. Families with no outcome variation drop out
     of the conditional likelihood, which is the point: only internal contrasts
     identify the coefficient.
  D. Same with rung position as a continuous term.
  E. Robustness: excluding NONE collapses, and across TOTAL thresholds.
  F. A linear-probability family-fixed-effects model with clustered SEs, as a
     specification cross-check.

Outputs: exp4_results.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, importlib.util, collections
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from scipy import stats

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)


def load():
    rows = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            for i in range(len(th)):
                rows.append(dict(family_id=d["family_id"], position=i + 1,
                                 new=th[i] or "",
                                 orig=(tho[i] if i < len(tho) else "") or ""))
    df = pd.DataFrame(rows).merge(
        pd.read_csv(AUDIT_CSV)[["family_id", "position", "done", "contaminated",
                                "is_none_replacement", "combined_sim", "severity"]],
        on=["family_id", "position"], how="inner")
    for col in ["done", "contaminated", "is_none_replacement"]:
        df[col] = df[col].astype(str) == "True"
    df["tok_orig"] = df.orig.map(lambda s: len(ap.tokenize(s)))
    df["tok_new"] = df.new.map(lambda s: len(ap.tokenize(s)))
    df["log_tok_orig"] = np.log1p(df.tok_orig)
    df["log_tok_new"] = np.log1p(df.tok_new)
    df["is_total"] = df.severity.fillna("") == "total"
    df["rung_gt1"] = (df.position > 1).astype(int)
    return df[df.contaminated].copy()


def clogit(data, xcols, ycol="is_total"):
    """Conditional logit with family fixed effects."""
    res = ConditionalLogit(data[ycol].astype(float), data[xcols].astype(float),
                           groups=data.family_id).fit(disp=False)
    n_groups = data.family_id.nunique()
    informative = int(data.groupby("family_id")[ycol].nunique().gt(1).sum())
    out = {c: dict(coef=float(res.params[c]), se=float(res.bse[c]),
                   z=float(res.tvalues[c]), p=float(res.pvalues[c]),
                   odds_ratio=float(np.exp(res.params[c])),
                   or_ci=[float(np.exp(res.params[c] - 1.96 * res.bse[c])),
                          float(np.exp(res.params[c] + 1.96 * res.bse[c]))])
            for c in res.params.index}
    out["_n_obs"] = int(len(data))
    out["_n_families"] = int(n_groups)
    out["_n_families_informative"] = informative
    return out


def main():
    c = load()
    out = {}

    # ---------------------------------------------------------------- A sample
    has_r1 = set(c.loc[c.position == 1, "family_id"])
    has_later = set(c.loc[c.position > 1, "family_id"])
    both = has_r1 & has_later
    sub = c[c.family_id.isin(both)].copy()
    out["sample"] = dict(
        rewritten_rungs_all=int(len(c)),
        families_with_any_rewrite=int(c.family_id.nunique()),
        families_with_rewritten_rung1=len(has_r1),
        families_with_rewritten_later_rung=len(has_later),
        families_with_both=len(both),
        rungs_in_contrast_sample=int(len(sub)),
        mean_rewritten_rungs_per_family=float(sub.groupby("family_id").size().mean()),
    )

    # ---------------------------------------------------------------- B paired
    # each family: rung-1 TOTAL vs its later rewritten rungs
    pair_rows = []
    for fid, g in sub.groupby("family_id"):
        r1 = bool(g.loc[g.position == 1, "is_total"].iloc[0])
        later = g[g.position > 1]
        pair_rows.append(dict(family_id=fid, r1_total=r1,
                              later_any_total=bool(later.is_total.any()),
                              later_all_total=bool(later.is_total.all()),
                              later_share=float(later.is_total.mean()),
                              first_later_total=bool(later.sort_values("position").is_total.iloc[0]),
                              n_later=int(len(later))))
    pairs = pd.DataFrame(pair_rows)
    b01 = int(((~pairs.r1_total) & pairs.first_later_total).sum())   # rung1 no, later yes
    b10 = int((pairs.r1_total & (~pairs.first_later_total)).sum())   # rung1 yes, later no
    mcnemar_p = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue) if (b01 + b10) else float("nan")
    out["paired"] = dict(
        n_families=int(len(pairs)),
        rung1_total_rate=float(pairs.r1_total.mean()),
        first_later_total_rate=float(pairs.first_later_total.mean()),
        later_any_total_rate=float(pairs.later_any_total.mean()),
        mean_later_share=float(pairs.later_share.mean()),
        discordant_later_worse=b01, discordant_rung1_worse=b10,
        mcnemar_exact_p=mcnemar_p,
        odds_ratio_discordant=(b01 / b10 if b10 else float("inf")),
        families_later_strictly_worse=int((pairs.later_share > pairs.r1_total.astype(float)).sum()),
        families_rung1_strictly_worse=int((pairs.later_share < pairs.r1_total.astype(float)).sum()),
        families_tied=int((pairs.later_share == pairs.r1_total.astype(float)).sum()),
    )

    # ---------------------------------------------------------------- C/D models
    out["models"] = {
        "fe_rung_only": clogit(sub, ["rung_gt1"]),
        "fe_rung_plus_orig_len": clogit(sub, ["rung_gt1", "log_tok_orig"]),
        "fe_rung_plus_both_len": clogit(sub, ["rung_gt1", "log_tok_orig", "log_tok_new"]),
        "fe_position_plus_both_len": clogit(sub, ["position", "log_tok_orig", "log_tok_new"]),
    }
    # the same models on every rewritten rung, not just the contrast sample:
    # families without an internal contrast drop out of the conditional
    # likelihood automatically, so this should agree closely
    out["models_all_rewritten"] = {
        "fe_rung_only": clogit(c, ["rung_gt1"]),
        "fe_rung_plus_both_len": clogit(c, ["rung_gt1", "log_tok_orig", "log_tok_new"]),
    }

    # ---------------------------------------------------------------- E robustness
    sub_nn = sub[~sub.is_none_replacement]
    keep = sub_nn.groupby("family_id").position.agg(lambda s: (s == 1).any() and (s > 1).any())
    sub_nn = sub_nn[sub_nn.family_id.isin(keep[keep].index)]
    out["excluding_none"] = dict(
        n_rungs=int(len(sub_nn)), n_families=int(sub_nn.family_id.nunique()),
        model=clogit(sub_nn, ["rung_gt1", "log_tok_orig", "log_tok_new"]))

    sens = []
    for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        s = sub.copy()
        s["is_total"] = s.combined_sim < thr
        m = clogit(s, ["rung_gt1", "log_tok_orig", "log_tok_new"])
        sens.append(dict(threshold=thr, odds_ratio=m["rung_gt1"]["odds_ratio"],
                         or_ci=m["rung_gt1"]["or_ci"], p=m["rung_gt1"]["p"],
                         n_families_informative=m["_n_families_informative"]))
    out["threshold_sensitivity"] = sens

    # ---------------------------------------------------------------- F LPM
    d = pd.get_dummies(sub.family_id.astype("category"), prefix="fam", drop_first=True)
    X = pd.concat([sub[["rung_gt1", "log_tok_orig", "log_tok_new"]].astype(float),
                   d.astype(float)], axis=1)
    X = sm.add_constant(X, has_constant="add")
    lpm = sm.OLS(sub.is_total.astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": sub.family_id})
    out["lpm_family_fe"] = dict(
        coef_rung_gt1=float(lpm.params["rung_gt1"]),
        se=float(lpm.bse["rung_gt1"]), p=float(lpm.pvalues["rung_gt1"]),
        ci=[float(lpm.conf_int().loc["rung_gt1", 0]), float(lpm.conf_int().loc["rung_gt1", 1])],
        n_obs=int(lpm.nobs), n_family_dummies=int(d.shape[1]))

    with open(os.path.join(RESULTS, "exp4_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    m = out["models"]["fe_rung_plus_both_len"]["rung_gt1"]
    print(json.dumps(out["sample"], indent=1))
    print(json.dumps(out["paired"], indent=1))
    print(f"FE logit (length-controlled): OR {m['odds_ratio']:.3f} "
          f"[{m['or_ci'][0]:.3f}, {m['or_ci'][1]:.3f}] p={m['p']:.3g}; "
          f"informative families "
          f"{out['models']['fe_rung_plus_both_len']['_n_families_informative']}")
    print(f"LPM family FE: +{100*out['lpm_family_fe']['coef_rung_gt1']:.1f} pp "
          f"p={out['lpm_family_fe']['p']:.3g}")


main()
