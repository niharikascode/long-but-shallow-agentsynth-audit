"""Experiment 1: is the severity-by-rung result a length/selection artifact?

Inputs : rung_text.jsonl (extracted trajectory text), audit_per_rung.csv
Outputs: exp1_results.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, math, random, importlib.util
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats


spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)          # module guards its CLI under __main__


def load():
    rows = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th = d["task_history"] or []
            tho = d["task_history_original"] or []
            lv = d.get("task_levels") or []
            cmds = d.get("commands") or []
            for i in range(len(th)):
                new = th[i] or ""
                orig = (tho[i] if i < len(tho) else "") or ""
                rows.append(dict(
                    family_id=d["family_id"], position=i + 1,
                    new_text=new, orig_text=orig,
                    level_text=lv[i] if i < len(lv) else "",
                    n_cmds=len(cmds[i]) if i < len(cmds) and cmds[i] is not None else np.nan,
                ))
    txt = pd.DataFrame(rows)
    aud = pd.read_csv(AUDIT_CSV)
    aud["family_id"] = aud["family_id"].astype(int)
    df = txt.merge(aud[["family_id", "position", "done", "action_count", "hit_cap",
                        "contaminated", "is_none_replacement", "jaccard_sim",
                        "seq_ratio_sim", "combined_sim", "severity"]],
                   on=["family_id", "position"], how="inner")
    for col in ["done", "hit_cap", "contaminated", "is_none_replacement"]:
        df[col] = df[col].astype(str) == "True"
    df["tok_orig"] = df["orig_text"].map(lambda s: len(ap.tokenize(s)))
    df["tok_new"] = df["new_text"].map(lambda s: len(ap.tokenize(s)))
    df["kw_orig"] = df["orig_text"].map(lambda s: len(ap.keyword_set(s)))
    df["kw_new"] = df["new_text"].map(lambda s: len(ap.keyword_set(s)))
    df["char_orig"] = df["orig_text"].str.len()
    df["char_new"] = df["new_text"].str.len()
    df["tok_level"] = df["level_text"].map(lambda s: len(ap.tokenize(s)))
    df["is_total"] = df["severity"].fillna("") == "total"
    df["rung_gt1"] = (df["position"] > 1).astype(int)
    return df


def clustered_logit(df, ycol, xcols, groups):
    X = sm.add_constant(df[xcols].astype(float), has_constant="add")
    m = sm.GLM(df[ycol].astype(float), X, family=sm.families.Binomial())
    res = m.fit(cov_type="cluster", cov_kwds={"groups": df[groups]})
    params = {c: dict(coef=float(res.params[c]), se=float(res.bse[c]),
                      z=float(res.tvalues[c]), p=float(res.pvalues[c]),
                      odds_ratio=float(np.exp(res.params[c])),
                      or_ci=[float(np.exp(res.params[c] - 1.96 * res.bse[c])),
                             float(np.exp(res.params[c] + 1.96 * res.bse[c]))])
              for c in res.params.index}
    return params, res


def cmh(tables):
    """Mantel-Haenszel common odds ratio + test over 2x2 tables (a,b,c,d)."""
    num = den = s_num = s_den = var = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        s_num += a
        s_den += (a + b) * (a + c) / n
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        var += (r1 * r2 * c1 * c2) / (n * n * (n - 1))
    chi = (abs(s_num - s_den) - 0.5) ** 2 / var if var > 0 else float("nan")
    return dict(or_mh=(num / den if den else float("nan")), chi2=float(chi),
                p=float(stats.chi2.sf(chi, 1)) if var > 0 else float("nan"))


def two_prop(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    z = (p2 - p1) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p2 - p1
    return dict(p1=p1, p2=p2, diff_pp=100 * d, z=float(z),
                p=float(2 * stats.norm.sf(abs(z))),
                ci_pp=[100 * (d - 1.96 * se), 100 * (d + 1.96 * se)])


def main():
    df = load()
    out = {"n_rungs": int(len(df)), "n_families": int(df.family_id.nunique())}

    # A. per-rung descriptives
    desc = []
    for p, g in df.groupby("position"):
        c = g[g.contaminated]
        desc.append(dict(
            rung=int(p), n=int(len(g)), n_contam=int(len(c)),
            rewrite_rate=float(g.contaminated.mean()),
            done_rate=float(g.done.mean()),
            mean_actions=float(g.action_count.mean()),
            mean_actions_contam=float(c.action_count.mean()),
            tok_orig_mean=float(g.tok_orig.mean()), tok_orig_median=float(g.tok_orig.median()),
            tok_orig_mean_contam=float(c.tok_orig.mean()),
            tok_new_mean=float(c.tok_new.mean()), tok_new_median=float(c.tok_new.median()),
            tok_level_mean=float(g.tok_level.mean()),
            jaccard_mean=float(c.jaccard_sim.mean()), jaccard_median=float(c.jaccard_sim.median()),
            seq_mean=float(c.seq_ratio_sim.mean()), seq_median=float(c.seq_ratio_sim.median()),
            combined_mean=float(c.combined_sim.mean()), combined_median=float(c.combined_sim.median()),
            combined_q25=float(c.combined_sim.quantile(.25)), combined_q75=float(c.combined_sim.quantile(.75)),
            total_share=float(c.is_total.mean()),
            none_share=float(c.is_none_replacement.mean()),
        ))
    out["per_rung"] = desc

    # B. rewrite rate ~ rung position
    dfa = df.assign(y=df.contaminated.astype(int))
    out["model_rewrite_linear"], _ = clustered_logit(dfa, "y", ["position"], "family_id")
    d1, d26 = df[df.position == 1], df[df.position > 1]
    out["rewrite_rung1_vs_rest"] = two_prop(int(d1.contaminated.sum()), len(d1),
                                            int(d26.contaminated.sum()), len(d26))

    # C. P(total | rewrite) with length controls
    c = df[df.contaminated].copy()
    c["log_tok_orig"] = np.log1p(c.tok_orig)
    c["log_tok_new"] = np.log1p(c.tok_new)
    out["contam_action_count_values"] = sorted(set(int(v) for v in c.action_count.unique()))
    models = {
        "m1_rung_only": ["rung_gt1"],
        "m2_rung_plus_orig_len": ["rung_gt1", "log_tok_orig"],
        "m3_rung_plus_both_len": ["rung_gt1", "log_tok_orig", "log_tok_new"],
        "m4_len_only": ["log_tok_orig", "log_tok_new"],
        "m5_position_plus_len": ["position", "log_tok_orig", "log_tok_new"],
    }
    out["models_total"] = {}
    for k, cols in models.items():
        params, res = clustered_logit(c.assign(y=c.is_total.astype(int)), "y", cols, "family_id")
        out["models_total"][k] = {"params": params, "aic": float(res.aic), "n": int(res.nobs)}

    # D. matched length bins
    for keyname, col, nbins in [("bins_tok_orig_5", "tok_orig", 5),
                                ("bins_tok_orig_10", "tok_orig", 10)]:
        try:
            c["_bin"] = pd.qcut(c[col], nbins, duplicates="drop")
        except ValueError:
            continue
        tables, rowsout = [], []
        for b, g in c.groupby("_bin", observed=True):
            g1, g2 = g[g.position == 1], g[g.position > 1]
            if len(g1) == 0 or len(g2) == 0:
                continue
            a = int(g1.is_total.sum()); bb = int(len(g1) - g1.is_total.sum())
            cc = int(g2.is_total.sum()); dd = int(len(g2) - g2.is_total.sum())
            tables.append((a, bb, cc, dd))
            rowsout.append(dict(bin=str(b), n_rung1=int(len(g1)), n_rung2_6=int(len(g2)),
                                total1=float(g1.is_total.mean()),
                                total2=float(g2.is_total.mean()),
                                diff_pp=100 * float(g2.is_total.mean() - g1.is_total.mean())))
        out[keyname] = {"rows": rowsout, "cmh": cmh(tables)}

    # E. negative control: cross-family pairing within rung.
    # A plain shuffle leaves ~3.6% of items paired with their own rewrite, which
    # would bias the control toward the real condition, so we use a derangement
    # (cyclic shift of a shuffled order: no element keeps its own position).
    rng = random.Random(0)
    ctrl = []
    for p, g in c.groupby("position"):
        orig = list(g.orig_text)
        new = list(g.new_text)
        # derangement: walk a random cycle, mapping p[k] -> p[k+1], so no index
        # is ever paired with itself (a plain shuffle leaves ~3.6% self-pairs,
        # and shifting the shuffled index list does not fix that)
        perm = list(range(len(new)))
        rng.shuffle(perm)
        order = [0] * len(new)
        for k in range(len(perm)):
            order[perm[k]] = perm[(k + 1) % len(perm)]
        shuf = [new[order[i]] for i in range(len(new))]
        self_pairs = sum(1 for i in range(len(new)) if shuf[i] == new[i])
        sims = [ap.combined_similarity(o, n) for o, n in zip(orig, shuf)]
        ctrl.append(dict(rung=int(p), n=len(sims), self_pairs=int(self_pairs),
                         mean_sim=float(np.mean(sims)),
                         total_share=float(np.mean([s < 0.30 for s in sims]))))
    out["negative_control_shuffled"] = ctrl

    # F. threshold sensitivity
    sens = []
    for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        c["_t"] = c.combined_sim < thr
        g1, g2 = c[c.position == 1], c[c.position > 1]
        tp = two_prop(int(g1._t.sum()), len(g1), int(g2._t.sum()), len(g2))
        params, _ = clustered_logit(c.assign(y=c._t.astype(int)), "y",
                                    ["rung_gt1", "log_tok_orig", "log_tok_new"], "family_id")
        sens.append(dict(threshold=thr, rung1=tp["p1"], rung2_6=tp["p2"],
                         diff_pp=tp["diff_pp"], p=tp["p"],
                         adj_or=params["rung_gt1"]["odds_ratio"],
                         adj_p=params["rung_gt1"]["p"]))
    out["threshold_sensitivity"] = sens

    # G. NONE-collapse: a length-free severity signal
    g1, g2 = c[c.position == 1], c[c.position > 1]
    out["none_rung1_vs_rest"] = two_prop(int(g1.is_none_replacement.sum()), len(g1),
                                         int(g2.is_none_replacement.sum()), len(g2))
    cn = c[~c.is_none_replacement]
    g1, g2 = cn[cn.position == 1], cn[cn.position > 1]
    out["total_excluding_none"] = two_prop(int(g1.is_total.sum()), len(g1),
                                           int(g2.is_total.sum()), len(g2))
    out["total_excluding_none_adjusted"], _ = clustered_logit(
        cn.assign(y=cn.is_total.astype(int)), "y",
        ["rung_gt1", "log_tok_orig", "log_tok_new"], "family_id")

    with open(os.path.join(RESULTS, "exp1_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    df.to_json(os.path.join(DATA, "rungs.jsonl"), orient="records", lines=True)
    print("n_rungs", out["n_rungs"], "n_families", out["n_families"])
    print("wrote exp1_results.json")


main()
