"""Export the 148-family integrity-filtered subset the paper releases.

`recompute_table1.py` builds the list of qualifying families in a local variable
(`genuine`) and reports only its length. This reproduces the published selection exactly, by importing the audit's own
classifier functions rather than reimplementing them, and writes the subset out.

Filter (verbatim from table1.json's own definition):
  self-contained-artifact tier AND no NONE-collapsed rung
  AND non-degenerate rung-1 AND genuine escalation (jaccard < 0.40)

Outputs: release/usable_core_148.csv, release/usable_core_148.jsonl, README
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BASE, PKG, AUDIT_CSV
import json, csv, re, importlib.util

ALL_TASKS = os.path.join(os.environ.get("AGENTSYNTH_DIR", "AgentSynth"), "all_tasks.jsonl")
OUT = os.path.join(BASE, "release")

spec = importlib.util.spec_from_file_location(
    "rt", os.path.join(PKG, "code", "recompute_table1.py"))
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)          # main() is under __main__, nothing runs


def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = [json.loads(l) for l in open(ALL_TASKS, encoding="utf-8")]
    rungs = list(csv.DictReader(open(AUDIT_CSV, encoding="utf-8")))

    none_fams = {int(r["family_id"]) for r in rungs
                 if r.get("is_none_replacement") == "True"}

    labels = [rt.classify_verifiability(t.get("task_level_6", "")) for t in tasks]
    t1 = []
    for i, lab in enumerate(labels):
        if lab != "ARTIFACT":
            continue
        txt = tasks[i].get("task_level_6", "").lower()
        if not any(re.search(p, txt) for p in rt.WEBDEP):
            t1.append(i)

    t1_clean = [i for i in t1 if (i + 1) not in none_fams]
    genuine, partial, collapsed, degenerate = [], [], [], []
    for i in t1_clean:
        l1, l6 = tasks[i].get("task_level_1", ""), tasks[i].get("task_level_6", "")
        if rt.is_degenerate(l1):
            degenerate.append(i)
            continue
        j = rt.jaccard(l1, l6)
        (genuine if j < 0.40 else partial if j < 0.65 else collapsed).append(i)

    published = json.load(open(os.path.join(PKG, "results", "table1.json")))
    assert len(genuine) == published["usable_core"]["n"] == 148, \
        f"selection drifted: got {len(genuine)}, table1.json says {published['usable_core']['n']}"
    assert (len(t1), len(t1_clean), len(partial), len(collapsed), len(degenerate)) == (
        published["ladder"]["t1_self_contained_artifact"],
        published["ladder"]["t1_clean_after_integrity_filter"],
        published["ladder"]["partial"], published["ladder"]["collapsed"],
        published["ladder"]["degenerate_rung1_excluded"]), "ladder counts drifted"

    rows = []
    for i in sorted(genuine):
        t = tasks[i]
        rows.append({"family_id": i + 1,
                     "jaccard_rung1_rung6": round(rt.jaccard(t.get("task_level_1", ""),
                                                             t.get("task_level_6", "")), 4),
                     **{f"task_level_{k}": t.get(f"task_level_{k}", "") for k in range(1, 7)}})

    csv_path = os.path.join(OUT, "usable_core_148.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "usable_core_148.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    readme = f"""# Integrity-filtered subset: {len(rows)} AgentSynth families

The subset the paper reports as its usable core, released as data rather than as
a count. Family ids are 1-indexed and index `all_tasks.jsonl` in the public
AgentSynth release (line 1 = family 1).

## Selection

A family is included when all four hold:

1. its rung-6 instruction is in the **self-contained artifact** verifiability
   tier (keyword rule, `audit_pipeline.py` / `recompute_table1.py`)
2. **no rung** in the family had its label collapse to the literal `NONE`
3. its rung-1 text is **not degenerate** (non-empty, not `NONE`, English, >= 3 words)
4. **genuine escalation**: token Jaccard between rung 1 and rung 6 < 0.40

Funnel, matching Table 1 of the paper:

| stage | families |
|---|---|
| all | {len(tasks):,} |
| self-contained artifact tier | {len(t1)} |
| ... and no NONE-collapsed rung | {len(t1_clean)} |
| ... and non-degenerate rung 1 | {len(t1_clean) - len(degenerate)} |
| ... and genuine escalation (jaccard < 0.40) | **{len(genuine)}** |

Excluded at the last step: {len(partial)} partial (0.40 <= j < 0.65),
{len(collapsed)} collapsed (j >= 0.65), {len(degenerate)} degenerate rung-1.

## Caveats

These families pass an integrity and verifiability filter. That is not a claim
that their labels are correct: {len(rows)} families still contain rungs whose
labels were rewritten after budget exhaustion. The filter removes families whose
*release-level* structure is unusable, not every corrupted rung.

The verifiability tier is a keyword rule whose agreement with independent judges
is the weakest of the three classifiers in the paper; treat tier membership as
an estimate under a documented rule.

## Files

- `usable_core_148.csv` - family id, rung1-rung6 jaccard, all six instructions
- `usable_core_148.jsonl` - the same rows as JSON lines

Regenerate with `code/export_usable_core.py`, which imports the audit's own
classifier functions and asserts the counts still match `results/table1.json`.
"""
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(readme)

    print(f"families: {len(rows)}   funnel {len(tasks)} -> {len(t1)} -> {len(t1_clean)} -> {len(genuine)}")
    print(f"jaccard range {min(r['jaccard_rung1_rung6'] for r in rows):.3f} - "
          f"{max(r['jaccard_rung1_rung6'] for r in rows):.3f}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
