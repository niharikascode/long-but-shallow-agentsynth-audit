"""
Recomputes every number in the paper's Table 1 (release-level audit) from the
released AgentSynth data, deterministically and with no LLM in the loop.

This exists because the original audit's cached intermediate files
(_integrity_map.json, _verif_labels.json, _ladder_split.json, _base_set.json)
were not preserved, so Table 1's numbers could not be independently reproduced.
Everything here is recomputed from two on-disk sources only:
  - all_tasks.jsonl        (1,016 families x 6 instruction levels)
  - audit_per_rung.csv     (6,096 rungs, produced by audit_pipeline.py)

Usage: python recompute_table1.py [--agentsynth-dir DIR] [--out results/table1.json]
"""
import argparse, csv, json, os, re, sys
from collections import Counter

# --- verifiability keyword rules (verbatim from the original audit_agentsynth.py) ---
JUNK = [r'captcha', r'human verification', r'error message indicating', r'verification page']
WEB = [r'subscribe', r'sign up', r'sign-up', r'newsletter',
       r'create (a new )?(google |gmail )?account', r'log ?in', r'sign in',
       r'forum post', r'post (this|the|a) (title|comment|summary)', r'create a poll',
       r'add .{0,30}to (the |your )?(shopping )?cart', r'checkout', r'purchase',
       r'contact (us )?form', r'submit .{0,30}(inquiry|request|form)',
       r'fill .{0,40}(subscription|sign-?up|registration)', r'registration (form|process)',
       r'book (a|the)', r'reserve']
ART = [r'\.(xlsx|ods|odt|docx|txt|pdf|csv|md|py|cpp|jpg|png|gif|m3u|html|xcf)\b',
       r'save (it|the|this|a|as)', r'libreoffice (calc|writer|impress)', r'spreadsheet',
       r'gimp', r'visual studio code|vs code', r'text editor|nano',
       r'(create|make) (a )?(new )?(folder|directory|file|document|presentation|image)',
       r'rename', r'move (it|the|this|.{0,20}file)', r'export', r'download', r'playlist',
       r'thunderbird', r'ubuntu calendar|calendar application', r'enter .{0,30}(cell|column|row)']
WEBDEP = [r'search (for|the|online)', r'searching', r'research', r'google', r'website',
          r'browser', r'chrome', r'online', r'news', r'current (weather|time|price)', r'latest']


def classify_verifiability(text):
    t = text.lower()
    if any(re.search(p, t) for p in JUNK):
        return "JUNK"
    art = any(re.search(p, t) for p in ART)
    web = any(re.search(p, t) for p in WEB)
    if art and web:
        return "MIXED"
    if art:
        return "ARTIFACT"
    if web:
        return "WEB-STATE"
    return "READ-ONLY"


def jaccard(a, b):
    A, B = set(re.findall(r"[a-z]{3,}", a.lower())), set(re.findall(r"[a-z]{3,}", b.lower()))
    return len(A & B) / max(1, len(A | B))


def is_degenerate(s):
    """Rung-1 text that a lexical escalation classifier cannot meaningfully score."""
    s = (s or "").strip()
    return (not s) or s.upper() == "NONE" or any(ord(c) > 127 for c in s) or len(s.split()) < 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentsynth-dir", default=os.environ.get("AGENTSYNTH_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth")))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "table1.json"))
    args = ap.parse_args()

    tasks_path = os.path.join(args.agentsynth_dir, "all_tasks.jsonl")
    rung_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "audit_per_rung.csv")
    for p in (tasks_path, rung_csv):
        if not os.path.exists(p):
            sys.exit(f"missing required input: {p}")

    tasks = [json.loads(l) for l in open(tasks_path, encoding="utf-8")]
    rungs = list(csv.DictReader(open(rung_csv, encoding="utf-8")))
    n_fam = len(tasks)

    # ---- 1. scale ----
    scale = {"families": n_fam, "levels_per_family": 6, "total_rungs": len(rungs)}

    # ---- 2. integrity: families with >=1 rung whose label collapsed to NONE ----
    none_fams, contaminated_rungs, done_true = set(), 0, 0
    for r in rungs:
        if r["contaminated"] == "True":
            contaminated_rungs += 1
        if r["done"] == "True":
            done_true += 1
        if r.get("is_none_replacement") == "True":
            none_fams.add(int(r["family_id"]))
    integrity = {
        "families_with_at_least_one_NONE_slot": len(none_fams),
        "families_with_at_least_one_NONE_slot_pct": round(100 * len(none_fams) / n_fam, 2),
        "contaminated_rungs": contaminated_rungs,
        "contaminated_rungs_pct": round(100 * contaminated_rungs / len(rungs), 2),
        "done_true_rungs": done_true,
    }

    # ---- 3. verifiability tiers over the FINAL (rung-6) instruction ----
    labels = [classify_verifiability(t.get("task_level_6", "")) for t in tasks]
    tier_counts = dict(Counter(labels))
    # split ARTIFACT by web-dependence
    t1, t2 = [], []
    for i, lab in enumerate(labels):
        if lab != "ARTIFACT":
            continue
        txt = tasks[i].get("task_level_6", "").lower()
        (t2 if any(re.search(p, txt) for p in WEBDEP) else t1).append(i)
    unverifiable = sum(tier_counts.get(k, 0) for k in ("READ-ONLY", "WEB-STATE", "JUNK"))
    verifiability = {
        "tier_counts": tier_counts,
        "artifact_self_contained": len(t1),
        "artifact_web_dependent": len(t2),
        "unverifiable_by_construction": unverifiable,
        "unverifiable_by_construction_pct": round(100 * unverifiable / n_fam, 2),
    }

    # ---- 4. ladder escalation over self-contained-artifact families with clean integrity ----
    t1_clean = [i for i in t1 if (i + 1) not in none_fams]
    genuine, partial, collapsed, degenerate = [], [], [], []
    for i in t1_clean:
        l1, l6 = tasks[i].get("task_level_1", ""), tasks[i].get("task_level_6", "")
        if is_degenerate(l1):
            degenerate.append(i)
            continue
        j = jaccard(l1, l6)
        (genuine if j < 0.40 else partial if j < 0.65 else collapsed).append(i)
    ladder = {
        "t1_self_contained_artifact": len(t1),
        "t1_clean_after_integrity_filter": len(t1_clean),
        "genuine": len(genuine), "partial": len(partial), "collapsed": len(collapsed),
        "degenerate_rung1_excluded": len(degenerate),
    }

    # corpus-wide degenerate rung-1 count (reported as its own defect)
    degen_all = sum(1 for t in tasks if is_degenerate(t.get("task_level_1", "")))
    ladder["degenerate_rung1_corpus_wide"] = degen_all
    ladder["degenerate_rung1_corpus_wide_pct"] = round(100 * degen_all / n_fam, 2)

    usable_core = len(genuine)
    out = {
        "scale": scale,
        "integrity": integrity,
        "verifiability": verifiability,
        "ladder": ladder,
        "usable_core": {
            "definition": "self-contained-artifact tier AND no NONE-collapsed rung AND "
                          "non-degenerate rung-1 AND genuine (jaccard<0.40) escalation",
            "n": usable_core,
            "pct_of_families": round(100 * usable_core / n_fam, 2),
        },
        "_provenance": {
            "inputs": [os.path.abspath(tasks_path), os.path.abspath(rung_csv)],
            "note": "Recomputed from scratch; the original audit's cached intermediates "
                    "were not preserved. Verifiability keyword lists are verbatim from "
                    "the original audit_agentsynth.py.",
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nwritten: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
