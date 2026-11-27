"""Three figures computed for the arXiv version, not produced by the earlier scripts.

1. Cochran-Armitage trend test on original-task verifier pass rates by rewrite severity
   (counts as reported by score_verifier_replay.py in VERIFIER_REPLAY.md).
2. Round-1 verifiability agreement with the two ARTIFACT sub-labels merged. The rubric
   asks judges for 'ARTIFACT (self-contained)' / 'ARTIFACT (web-dependent)' while the
   automated labels say 'ARTIFACT', and validate_audit.py scored by exact string match.
3. Per-annotator agreement at thresholds 0.25/0.55 (score_round2_annotations.py reports
   only the mean for the best pair).

Spends nothing. Run from this directory:  python arxiv_extra_checks.py
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import PKG as AUDIT_PKG  # the acl-2 submission package

# ---- 1. Cochran-Armitage trend (scores cosmetic=0, partial=1, total=2)
passed = np.array([9, 13, 1])
n = np.array([10, 20, 20])
s = np.array([0.0, 1.0, 2.0])
N, p = n.sum(), passed.sum() / n.sum()
T = (s * (passed - n * p)).sum()
V = p * (1 - p) * ((n * s * s).sum() - (n * s).sum() ** 2 / N)
z = T / np.sqrt(V)
print(f"1. Cochran-Armitage: z = {z:.2f}, two-sided p = {2 * norm.sf(abs(z)):.2e}")

# ---- 2. merged-label verifiability agreement
def merge(x):
    return (x or "").split(" (")[0].strip().upper()

val = json.load(open(os.path.join(AUDIT_PKG, "results", "validation_results.json")))["verifiability_tier"]
auto = val["auto_labels"]
strong = json.load(open(os.path.join(AUDIT_PKG, "results", "validation_strong_judge.json")))["labels"]
human_csv = os.path.join(AUDIT_PKG, "data", "human-annotated",
                         "blinded_sample_verifiability_tier_human annotated.csv")
human = [r["your_label"] for r in csv.DictReader(open(human_csv, encoding="utf-8"))]
judges = dict(val["model_labels"], human=human, **{"openai/gpt-5.1": strong})
print("2. verifiability agreement with the classifier, strict -> merged (of 40):")
for name, labels in judges.items():
    strict = sum(a.strip().lower() == (b or "").strip().lower() for a, b in zip(auto, labels))
    merged = sum(merge(a) == merge(b) for a, b in zip(auto, labels))
    print(f"   {name:28s} {strict:2d} ({100*strict/40:.1f}%) -> {merged:2d} ({100*merged/40:.1f}%)")
for name, labels in val["model_labels"].items():
    agree = sum(merge(a) == merge(b) for a, b in zip(labels, strong))
    print(f"   gpt-5.1 vs {name:20s} {agree}/40")

# ---- 3. per-annotator agreement at selected threshold pairs
import score_round2_annotations as r2
ann = {"human_review_1": r2.parse(os.path.join(r2.PACK, "human_review_1.txt")),
       "human_review_2": r2.parse(os.path.join(r2.PACK, "human_review_2.md"))}
key = list(csv.DictReader(open(os.path.join(r2.PACK, "severity_round2_key.csv"), encoding="utf-8")))
text = {}
for line in open(r2.RUNG_TEXT, encoding="utf-8"):
    d = json.loads(line)
    th, tho = d["task_history"] or [], d["task_history_original"] or []
    for i in range(len(th)):
        text[(d["family_id"], i + 1)] = ((tho[i] if i < len(tho) else "") or "", th[i] or "")
print("3. threshold pairs (total <, cosmetic >): human_review_1, human_review_2, mean")
for lo, hi in [(0.25, 0.55), (0.25, 0.60), (0.30, 0.70)]:
    accs = []
    for labels in ann.values():
        ok = []
        for k in key:
            o, r = text[(int(k["family_id"]), int(k["position"]))]
            sim = r2.ap.combined_similarity(o, r)
            pred = "cosmetic" if sim > hi else ("total" if sim < lo else "partial")
            ok.append(pred == labels[k["item_id"]]["label"])
        accs.append(100 * np.mean(ok))
    print(f"   {lo:.2f}/{hi:.2f}: {accs[0]:.1f}%  {accs[1]:.1f}%  {np.mean(accs):.1f}%")
