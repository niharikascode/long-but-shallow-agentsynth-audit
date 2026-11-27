"""Experiment 3: build a round-2 annotation pack for a second annotator.

Fixes a confound in round 1: the round-1 blinded sheets showed only the first
80 characters of each label (audit_pipeline.py:864-865), while the automated
classifier scored the FULL text. This pack ships full text.

Contents (severity task):
  A. the 39 round-1 items, re-issued with full text (re-annotation + comparison)
  B. borderline items straddling both thresholds (0.30 and 0.70)
  C. known-clean controls: done=True rungs, where the release did NOT rewrite
     the label, presented in the identical format (measures false-positive rate)
  D. a fresh stratified draw across the three severity buckets

Outputs: pack/severity_round2_blinded.csv (+ _key.csv), pack/README_annotator.md
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, csv, os, random, importlib.util
import pandas as pd

OUT = PACK
N_BORDERLINE = 30
N_CONTROL = 20
N_FRESH = 30
SEED = 20260916

os.makedirs(OUT, exist_ok=True)


def load_rungs():
    rows = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            for i in range(len(th)):
                rows.append(dict(family_id=d["family_id"], position=i + 1,
                                 task_history=th[i] or "",
                                 task_history_original=(tho[i] if i < len(tho) else "") or ""))
    txt = pd.DataFrame(rows)
    aud = pd.read_csv(AUDIT_CSV)
    df = txt.merge(aud[["family_id", "position", "done", "contaminated",
                        "combined_sim", "jaccard_sim", "seq_ratio_sim", "severity"]],
                   on=["family_id", "position"], how="inner")
    for c in ["done", "contaminated"]:
        df[c] = df[c].astype(str) == "True"
    return df


def main():
    rng = random.Random(SEED)
    df = load_rungs()
    contam = df[df.contaminated]
    clean = df[~df.contaminated]

    round1 = pd.read_csv(ROUND1_SEVERITY)
    r1_keys = set(zip(round1.family_id, round1.position))

    items = []

    def add(row, stratum):
        items.append(dict(
            family_id=int(row.family_id), position=int(row.position), stratum=stratum,
            original_label=row.task_history_original, recorded_label=row.task_history,
            auto_severity=(row.severity if isinstance(row.severity, str) else "none"),
            combined_sim=(None if pd.isna(row.combined_sim) else float(row.combined_sim)),
        ))

    # A. round-1 items, full text
    for _, r in contam.iterrows():
        if (r.family_id, r.position) in r1_keys:
            add(r, "A_round1_repeat")
    used = {(it["family_id"], it["position"]) for it in items}

    # B. borderline
    bl = contam[(contam.combined_sim.between(0.25, 0.35)) | (contam.combined_sim.between(0.65, 0.75))]
    bl = bl[~bl.apply(lambda r: (r.family_id, r.position) in used, axis=1)]
    for _, r in bl.sample(min(N_BORDERLINE, len(bl)), random_state=SEED).iterrows():
        add(r, "B_borderline")
    used = {(it["family_id"], it["position"]) for it in items}

    # C. known-clean controls (no rewrite happened)
    cl = clean.sample(min(N_CONTROL, len(clean)), random_state=SEED)
    for _, r in cl.iterrows():
        add(r, "C_clean_control")
    used = {(it["family_id"], it["position"]) for it in items}

    # D. fresh stratified draw across buckets
    per = max(1, N_FRESH // 3)
    for sev in ["cosmetic", "partial", "total"]:
        pool = contam[(contam.severity == sev)]
        pool = pool[~pool.apply(lambda r: (r.family_id, r.position) in used, axis=1)]
        for _, r in pool.sample(min(per, len(pool)), random_state=SEED).iterrows():
            add(r, "D_fresh_" + sev)

    rng.shuffle(items)
    for n, it in enumerate(items, 1):
        it["item_id"] = f"S{n:03d}"

    blind_cols = ["item_id", "original_label", "recorded_label",
                  "your_label", "your_confidence_1to5", "your_note"]
    with open(os.path.join(OUT, "severity_round2_blinded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=blind_cols)
        w.writeheader()
        for it in items:
            w.writerow({"item_id": it["item_id"],
                        "original_label": it["original_label"],
                        "recorded_label": it["recorded_label"],
                        "your_label": "", "your_confidence_1to5": "", "your_note": ""})

    key_cols = ["item_id", "family_id", "position", "stratum", "auto_severity", "combined_sim"]
    with open(os.path.join(OUT, "severity_round2_key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=key_cols)
        w.writeheader()
        for it in items:
            w.writerow({k: it[k] for k in key_cols})

    readme = """# Round-2 severity annotation (second annotator)

You will see pairs of task descriptions from an automatically generated
benchmark. `original_label` is the task the system originally planned for a
step. `recorded_label` is the description the release actually stores for that
step. FULL text is shown; nothing is truncated.

Label each item with exactly one of:

- `cosmetic`  - the recorded label describes the same task as the original.
  Wording, ordering or detail may differ, but a person given either text would
  try to do the same thing.
- `partial`   - the recorded label keeps part of the original goal but drops,
  adds or changes a requirement, so the two are no longer interchangeable.
- `total`     - the recorded label describes a different task. The link to the
  original goal is gone (including the literal text `NONE`).

Also record confidence 1-5 and, where useful, a one-line note.

Do not try to guess what the automated classifier said; some items are included
precisely because they sit near its thresholds, and some are controls where no
rewrite occurred at all. Judge only the two texts in front of you.
"""
    with open(os.path.join(OUT, "README_annotator.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    counts = pd.Series([it["stratum"] for it in items]).value_counts().to_dict()
    print("items:", len(items))
    print(json.dumps(counts, indent=1))
    print("wrote", OUT)


main()
