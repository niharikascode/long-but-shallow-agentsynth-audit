# audit_agentsynth.py
# Deterministic audit of the AgentSynth release (no LLM involved).
# Reproduces the integrity, verifiability-tier, and ladder-escalation numbers
# in the paper's audit table (Table "tab:audit").
#
# Inputs (expected layout):
#   <data_dir>/all_tasks.jsonl          - 1,016 task families x 6 levels
#   <data_dir>/trajectory/*.zip         - released trajectories (1.json..1016.json)
# Outputs (written to <data_dir>):
#   _integrity_map.json   - per-task NONE/empty-step counts
#   _verif_labels.json    - per-task verifiability class (keyword-based)
#   _ladder_split.json    - genuine/partial/collapsed ladder indices (clean set)
#   _base_set.json        - usable base-task indices
# Run:  python audit_agentsynth.py [data_dir]   (default: ..\AgentSynth)

import json, re, sys, glob, zipfile, os
from collections import Counter

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth")

# ---------- 1. Integrity: empty (NONE) subtask slots, duplicates ----------
# Semantics per AgentSynth's own summarizer prompt: "If there is no completed
# action or no meaningful task, return 'NONE' in the task field."
def integrity():
    import time
    # reuse a completed map unless --force is given (the scan takes 5-10 min)
    map_path = os.path.join(DATA, "_integrity_map.json")
    if "--force" not in sys.argv and os.path.exists(map_path):
        res = {int(k): v for k, v in json.load(open(map_path)).items()}
        if len(res) >= 1000:
            print(f"[integrity] reusing existing {os.path.basename(map_path)} "
                  f"({len(res)} tasks); pass --force to rescan", flush=True)
            tot = len(res)
            w_none = sum(1 for v in res.values() if v["none"] > 0)
            print(f"[integrity] >=1 empty slot: {w_none} ({100*w_none/tot:.0f}%)", flush=True)
            return res
    strip = re.compile(r'"screenshots"\s*:\s*\[.*?\]\s*,\s*"done"', re.S)
    res = {}
    zips = sorted(glob.glob(os.path.join(DATA, "trajectory", "*.zip")))
    t0 = time.time()
    print(f"[integrity] scanning {len(zips)} zips; each file is ~36MB "
          f"(embedded screenshots), expect 5-10 min total...", flush=True)
    for zi, z in enumerate(zips):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.endswith(".json")]
            for k, name in enumerate(names):
                try:
                    txt = zf.read(name).decode("utf-8", errors="replace")
                    txt = strip.sub('"screenshots":[],"done"', txt)
                    r = json.loads(txt)
                except Exception:
                    continue
                th = [str(t).strip() for t in r.get("task_history", [])]
                idx = int(name.split(".")[0]) - 1          # row index = filenum-1
                reals = [t for t in th if t.upper() != "NONE"]
                low = [s.lower()[:60] for s in reals]
                res[idx] = {"none": len(th) - len(reals), "n": len(th),
                            "dup": int(len(low) != len(set(low)))}
                if (k + 1) % 25 == 0:
                    print(f"  zip {zi+1}/{len(zips)} ({os.path.basename(z)}): "
                          f"{k+1}/{len(names)} files | total {len(res)} tasks | "
                          f"{time.time()-t0:.0f}s elapsed", flush=True)
        print(f"[integrity] finished {os.path.basename(z)} "
              f"({len(res)} tasks so far, {time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(DATA, "_integrity_map.json"), "w"))
    tot = len(res)
    w_none = sum(1 for v in res.values() if v["none"] > 0)
    slots_none = sum(v["none"] for v in res.values())
    slots_all = sum(v["n"] for v in res.values())
    dups = sum(v["dup"] for v in res.values())
    print(f"[integrity] tasks={tot}  >=1 empty slot: {w_none} ({100*w_none/tot:.0f}%)  "
          f"empty slots: {slots_none}/{slots_all} ({100*slots_none/slots_all:.0f}%)  "
          f"duplicated subtask: {dups} ({100*dups/tot:.0f}%)")
    return res

# ---------- 2. Verifiability tiers (keyword-based; spot-check manually) ----------
JUNK = [r'captcha', r'human verification', r'error message indicating', r'verification page']
WEB  = [r'subscribe', r'sign up', r'sign-up', r'newsletter',
        r'create (a new )?(google |gmail )?account', r'log ?in', r'sign in',
        r'forum post', r'post (this|the|a) (title|comment|summary)', r'create a poll',
        r'add .{0,30}to (the |your )?(shopping )?cart', r'checkout', r'purchase',
        r'contact (us )?form', r'submit .{0,30}(inquiry|request|form)',
        r'fill .{0,40}(subscription|sign-?up|registration)', r'registration (form|process)',
        r'book (a|the)', r'reserve']
ART  = [r'\.(xlsx|ods|odt|docx|txt|pdf|csv|md|py|cpp|jpg|png|gif|m3u|html|xcf)\b',
        r'save (it|the|this|a|as)', r'libreoffice (calc|writer|impress)', r'spreadsheet',
        r'gimp', r'visual studio code|vs code', r'text editor|nano',
        r'(create|make) (a )?(new )?(folder|directory|file|document|presentation|image)',
        r'rename', r'move (it|the|this|.{0,20}file)', r'export', r'download', r'playlist',
        r'thunderbird', r'ubuntu calendar|calendar application', r'enter .{0,30}(cell|column|row)']
WEBDEP = [r'search (for|the|online)', r'searching', r'research', r'google', r'website',
          r'browser', r'chrome', r'online', r'news', r'current (weather|time|price)', r'latest']

def classify(t):
    if any(re.search(p, t) for p in JUNK): return "JUNK"
    art = any(re.search(p, t) for p in ART)
    web = any(re.search(p, t) for p in WEB)
    if art and web: return "MIXED"
    if art: return "ARTIFACT"
    if web: return "WEB-STATE"
    return "READ-ONLY"

def toks(s): return set(re.findall(r"[a-z]{3,}", s.lower()))
def jaccard(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / max(1, len(A | B))

def main():
    rows = [json.loads(l) for l in open(os.path.join(DATA, "all_tasks.jsonl"), encoding="utf-8")]
    integ = integrity()
    texts = [r["task_level_6"].lower() for r in rows]
    labels = [classify(t) for t in texts]
    json.dump(labels, open(os.path.join(DATA, "_verif_labels.json"), "w"))
    c = Counter(labels)
    print(f"[verifiability] {dict(c)}")

    # split ARTIFACT by web-dependence; join with integrity
    t1, t2 = [], []
    for i, lab in enumerate(labels):
        if lab != "ARTIFACT": continue
        (t2 if any(re.search(p, texts[i]) for p in WEBDEP) else t1).append(i)
    t1_clean = [i for i in t1 if integ.get(i, {}).get("none", 9) == 0]
    print(f"[tiers] T1 self-contained artifact: {len(t1)} (clean: {len(t1_clean)})   "
          f"T2 web-dependent artifact: {len(t2)}   "
          f"unusable: RO={c['READ-ONLY']} WS={c['WEB-STATE']} JUNK={c['JUNK']} MIX={c['MIXED']}")

    # ladder escalation within the clean set (lexical proxy)
    genuine  = [i for i in t1_clean if jaccard(rows[i]["task_level_1"], rows[i]["task_level_6"]) < 0.40]
    partial  = [i for i in t1_clean if 0.40 <= jaccard(rows[i]["task_level_1"], rows[i]["task_level_6"]) < 0.65]
    collapsed= [i for i in t1_clean if jaccard(rows[i]["task_level_1"], rows[i]["task_level_6"]) >= 0.65]
    print(f"[ladder] clean set: genuine={len(genuine)} partial={len(partial)} collapsed={len(collapsed)}")
    json.dump({"genuine": genuine, "partial": partial, "collapsed": collapsed},
              open(os.path.join(DATA, "_ladder_split.json"), "w"))
    json.dump({"t1_clean": t1_clean, "t1_all": t1, "t2": t2},
              open(os.path.join(DATA, "_base_set.json"), "w"))

if __name__ == "__main__":
    main()
