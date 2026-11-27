"""Experiment 2: does content injected by a rewritten label actually survive
into LATER official rung instructions, and how far does it travel?

Definition of injected content (distinctive keywords only, document frequency
below DF_CUTOFF of families):

  strict = keywords(rewrite_i) - keywords(every originally proposed label in
           the family).  Headline definition.
  loose  = keywords(rewrite_i) - keywords(original_i) only.  Reported for
           comparison; it over-attributes, because 41.7% of the tokens missing
           from rung i's own proposed label still occur in another proposed
           label of the same family, i.e. they are the family's own topic
           vocabulary and not something the rewrite introduced.

Carryover at distance d: at least K injected keywords appear in the official
instruction for rung i+d.

Negative control: the same test using a RANDOM OTHER family's injected set at
the same rung, which gives the chance alignment rate for distinctive vocabulary.

Outputs: exp2_results.json, exp2_examples.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, csv, random, importlib.util, collections
import numpy as np
from scipy import stats


DF_CUTOFF = 0.05      # a token is "distinctive" if it appears in < 5% of families
K_HITS = 2            # >= K distinctive injected tokens must appear downstream

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)


def load():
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
    return fams, contam


def build(fams, contam):
    fam_ids = sorted(fams)
    df_count = collections.Counter()
    for fid in fam_ids:
        d = fams[fid]
        seen = set()
        for s in (d["task_history"] or []) + (d["task_history_original"] or []) + (d.get("task_levels") or []):
            seen |= ap.keyword_set(s or "")
        df_count.update(seen)
    n_fam = len(fam_ids)
    distinctive = {t for t, c in df_count.items() if c / n_fam < DF_CUTOFF}

    injected, levels = {}, {}
    for fid in fam_ids:
        d = fams[fid]
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        levels[fid] = [ap.keyword_set(s or "") for s in (d.get("task_levels") or [])]
        all_orig = set()
        for s in tho:
            all_orig |= ap.keyword_set(s or "")
        for i in range(1, len(th) + 1):
            if i not in contam.get(fid, ()):
                continue
            new = ap.keyword_set(th[i - 1] or "")
            own = ap.keyword_set((tho[i - 1] if i - 1 < len(tho) else "") or "")
            injected[(fid, i)] = dict(
                strict=(new - all_orig) & distinctive,
                loose=(new - own) & distinctive,
                strict_raw=new - all_orig,
                loose_raw=new - own,
            )
    return fam_ids, distinctive, df_count, injected, levels, n_fam


def measure(defn, injected, levels, fam_ids):
    by_d = collections.defaultdict(lambda: dict(n=0, hit=0, hit1=0, testable=0))
    by_d_ctrl = collections.defaultdict(lambda: dict(n=0, hit=0, hit1=0, testable=0))
    rng = random.Random(0)
    examples = []
    fam_hit = collections.defaultdict(bool)

    for (fid, i) in injected:
        inj = injected[(fid, i)][defn]
        lv = levels[fid]
        for j in range(i, len(lv)):            # 0-indexed level j -> rung j+1 > i
            d = (j + 1) - i
            rec = by_d[d]
            rec["n"] += 1
            if inj:
                rec["testable"] += 1
                h = len(inj & lv[j])
                if h >= 1:
                    rec["hit1"] += 1
                if h >= K_HITS:
                    rec["hit"] += 1
                    fam_hit[fid] = True
                    if len(examples) < 40 and d >= 2:
                        examples.append(dict(family=fid, rung=i, level=j + 1, distance=d,
                                             shared=sorted(inj & lv[j])[:8]))
            # control: another family's injected set at the same rung
            ofid = rng.choice(fam_ids)
            tries = 0
            while ((ofid, i) not in injected or ofid == fid) and tries < 20:
                ofid = rng.choice(fam_ids); tries += 1
            if (ofid, i) not in injected or ofid == fid:
                continue
            cinj = injected[(ofid, i)][defn]
            crec = by_d_ctrl[d]
            crec["n"] += 1
            if cinj:
                crec["testable"] += 1
                h = len(cinj & lv[j])
                if h >= 1:
                    crec["hit1"] += 1
                if h >= K_HITS:
                    crec["hit"] += 1
    return dict(by_d=by_d, by_d_ctrl=by_d_ctrl, examples=examples, fam_hit=fam_hit)


def summarize(rec):
    t = rec["testable"]
    return dict(pairs=rec["n"], testable=t,
                rate_k=rec["hit"] / t if t else float("nan"),
                rate_1=rec["hit1"] / t if t else float("nan"),
                hits=rec["hit"], hits1=rec["hit1"])


def two_prop(a, na, b, nb):
    p1, p2 = a / na, b / nb
    p = (a + b) / (na + nb)
    z = (p1 - p2) / np.sqrt(p * (1 - p) * (1 / na + 1 / nb)) if 0 < p < 1 else float("nan")
    return dict(real=p1, control=p2, diff_pp=100 * (p1 - p2), z=float(z),
                p=float(2 * stats.norm.sf(abs(z))))


def main():
    fams, contam = load()
    fam_ids, distinctive, df_count, injected, levels, n_fam = build(fams, contam)
    res = {d: measure(d, injected, levels, fam_ids) for d in ["strict", "loose"]}

    out = {
        "params": dict(df_cutoff=DF_CUTOFF, k_hits=K_HITS,
                       n_distinctive_tokens=len(distinctive), n_vocab=len(df_count),
                       n_contaminated_rungs=len(injected),
                       headline_definition="strict"),
        "injected_set_sizes": {
            d: dict(mean=float(np.mean([len(v[d]) for v in injected.values()])),
                    share_nonempty=float(np.mean([len(v[d]) > 0 for v in injected.values()])))
            for d in ["strict", "loose"]
        },
    }

    for d in ["strict", "loose"]:
        by_d, by_c = res[d]["by_d"], res[d]["by_d_ctrl"]
        key = "" if d == "strict" else "_loose"
        out["by_distance" + key] = {str(k): summarize(by_d[k]) for k in sorted(by_d)}
        out["by_distance_control" + key] = {str(k): summarize(by_c[k]) for k in sorted(by_c)}
        out["real_vs_control" + key] = {
            str(k): two_prop(by_d[k]["hit"], by_d[k]["testable"],
                             by_c[k]["hit"], by_c[k]["testable"])
            for k in sorted(by_d) if by_d[k]["testable"] and by_c[k]["testable"]}
        fh = res[d]["fam_hit"]
        out["families_with_carryover" + key] = dict(
            n=int(sum(fh.values())), of=n_fam, pct=100.0 * sum(fh.values()) / n_fam)

    with open(os.path.join(RESULTS, "exp2_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(RESULTS, "exp2_examples.json"), "w") as f:
        json.dump(res["strict"]["examples"], f, indent=1)

    print("STRICT")
    print(json.dumps(out["by_distance"], indent=1))
    print(json.dumps(out["families_with_carryover"], indent=1))
    print("LOOSE families:", json.dumps(out["families_with_carryover_loose"]))


main()
