"""Does truncation actually explain the severity agreement gap, or only bound it?

The decisive test: if the judges were reasoning over the 80-char previews, their
labels should agree BETTER with what our classifier says about the previews than
with what it says about the full text. If they agree equally badly with both,
truncation is not the explanation, it is only a ceiling.

  A  agreement of each judge with classifier-on-full-text (the reported number)
  B  agreement of each judge with classifier-on-previews
  C  behaviour on the 9 items where the two classifier views disagree:
     do the judges side with the preview view?
  D  the ceiling argument stated honestly: how much of the gap CAN truncation
     account for, as an upper bound
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import PKG, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, importlib.util
import pandas as pd, numpy as np

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
DATA = os.path.join(PKG, "data")
RES = os.path.join(PKG, "results")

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

sev = pd.read_csv(os.path.join(DATA, "blinded_sample_contamination_severity.csv"))
aud = pd.read_csv(AUDIT_CSV)
m = (sev.merge(full, on=["family_id", "position"])
        .merge(aud[["family_id", "position", "combined_sim", "severity"]],
               on=["family_id", "position"]))


def bucket(s):
    return "cosmetic" if s > 0.70 else ("total" if s < 0.30 else "partial")


m["cls_full"] = m.severity
m["sim_prev"] = m.apply(lambda r: ap.combined_similarity(r.full_orig[:80], r.full_new[:80]), axis=1)
m["cls_prev"] = m.sim_prev.map(bucket)

# ---- judges -------------------------------------------------------------
hdir = os.path.join(DATA, "human-annotated")
hf = [f for f in os.listdir(hdir) if "severity" in f][0]
h = pd.read_csv(os.path.join(hdir, hf))
m = m.merge(h[["family_id", "position", "your_label"]], on=["family_id", "position"])
m["human"] = m.your_label_y.str.strip().str.lower()

judges = {"human": m.human.tolist()}
vr = json.load(open(os.path.join(RES, "validation_results.json")))


def find_labels(node, out):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "labels" and isinstance(v, list) and len(v) == len(m):
                out.append(("labels", v))
            find_labels(v, out)
    elif isinstance(node, list):
        for v in node:
            find_labels(v, out)


sev_block = None
for key, val in vr.items():
    if "sever" in key.lower():
        sev_block = val
if sev_block is None:
    for key, val in vr.items():
        if isinstance(val, dict) and "sever" in json.dumps(val)[:400].lower():
            sev_block = val
print("validation_results.json top-level keys:", list(vr.keys()))
if isinstance(sev_block, dict):
    print("severity block keys:", list(sev_block.keys()))
    for k, v in sev_block.items():
        if k == "model_labels" and isinstance(v, dict):
            for model, labs in v.items():          # one list per LLM judge
                if isinstance(labs, list) and len(labs) == len(m):
                    judges[model] = [str(x).strip().lower() for x in labs]
        elif isinstance(v, list) and len(v) == len(m) and all(isinstance(x, str) for x in v):
            judges[k] = [str(x).strip().lower() for x in v]

print()
print("=" * 72)
print("A/B  agreement with the classifier, full text vs previews")
print("=" * 72)
print(f"{'judge':<22} {'vs full text':>13} {'vs previews':>13} {'difference':>12}")
rows = []
for name, labs in judges.items():
    labs = pd.Series(labs, index=m.index)
    a = float((labs == m.cls_full).mean())
    b = float((labs == m.cls_prev).mean())
    rows.append((name, a, b))
    print(f"{name:<22} {100*a:>12.1f}% {100*b:>12.1f}% {100*(b-a):>+11.1f} pp")

print()
print("=" * 72)
print("C  the 9 items where the classifier's two views disagree")
print("=" * 72)
flip = m[m.cls_full != m.cls_prev]
print(f"{'family/rung':<14} {'full':<10} {'preview':<10} " +
      " ".join(f"{n:<12}" for n in judges))
sided_prev = {n: 0 for n in judges}
sided_full = {n: 0 for n in judges}
for i, r in flip.iterrows():
    cells = []
    for n, labs in judges.items():
        lab = pd.Series(labs, index=m.index)[i]
        cells.append(f"{lab:<12}")
        if lab == r.cls_prev:
            sided_prev[n] += 1
        if lab == r.cls_full:
            sided_full[n] += 1
    print(f"{str(r.family_id)+'/'+str(r.position):<14} {r.cls_full:<10} {r.cls_prev:<10} " + " ".join(cells))
print()
for n in judges:
    print(f"   {n:<22} sided with preview view {sided_prev[n]}/{len(flip)}, "
          f"with full-text view {sided_full[n]}/{len(flip)}")

print()
print("=" * 72)
print("D  what truncation can and cannot explain")
print("=" * 72)
self_dis = float((m.cls_full != m.cls_prev).mean())
best = rows[0]
print(f"   Classifier disagrees with itself across the two views on {100*self_dis:.0f}% of items,")
print(f"   so a judge who applied our exact rule to the visible text would still")
print(f"   score only about {100*(1-self_dis):.0f}% agreement. That is the CEILING truncation imposes.")
print(f"   Reported human agreement is {100*best[1]:.1f}%, i.e. {100*(1-self_dis-best[1]):.0f} pp below that ceiling.")
print()
print("   Whether truncation EXPLAINS the observed gap is answered by A/B and C above,")
print("   not by the 23% figure on its own.")
