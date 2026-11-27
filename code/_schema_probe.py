import json, re, glob, os
from collections import Counter

strip = re.compile(r'"screenshots"\s*:\s*\[.*?\]\s*,\s*"done"', re.S)
TRAJ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth", "trajectory")

subdirs = sorted([d for d in glob.glob(TRAJ+"/*") if os.path.isdir(d) and os.path.basename(d).isdigit()],
                  key=lambda p: int(os.path.basename(p)))

key_sets = Counter()
n_rungs_dist = Counter()
len_mismatch = []
none_in_original = []
none_in_history = []
total_files = 0
extra_key_files = []
KNOWN = {'thoughts','actions','commands','screenshots','done','task_history',
         'task_history_original','info_history','persona','summary_task','task_levels'}

for sd in subdirs:
    files = sorted(glob.glob(sd+"/*.json"), key=lambda p: int(os.path.basename(p).split(".")[0]))
    for fp in files:
        total_files += 1
        txt = open(fp, encoding="utf-8", errors="replace").read()
        txt = strip.sub('"screenshots":[],"done"', txt)
        try:
            d = json.loads(txt)
        except Exception as e:
            print("PARSE FAIL", fp, e)
            continue
        keys = frozenset(d.keys())
        key_sets[keys] += 1
        if keys - KNOWN:
            extra_key_files.append((fp, sorted(keys - KNOWN)))
        n = len(d.get("done", []))
        n_rungs_dist[n] += 1
        for field in ['task_history','task_history_original','actions','commands','thoughts','info_history','task_levels']:
            if len(d.get(field, [])) != n:
                len_mismatch.append((fp, field, len(d.get(field, [])), n))
        for i, th in enumerate(d.get('task_history_original', [])):
            if str(th).strip().upper() == 'NONE':
                none_in_original.append((fp, i))
        for i, th in enumerate(d.get('task_history', [])):
            if str(th).strip().upper() == 'NONE':
                none_in_history.append((fp, i))

print(f"total_files={total_files}")
print(f"distinct key-sets: {len(key_sets)}")
for ks, c in key_sets.items():
    print(f"  count={c}: {sorted(ks)}")
print(f"n_rungs distribution: {dict(n_rungs_dist)}")
print(f"length mismatches: {len(len_mismatch)} (sample: {len_mismatch[:10]})")
print(f"files with extra/unknown keys: {len(extra_key_files)} (sample: {extra_key_files[:10]})")
print(f"NONE in task_history_original: {len(none_in_original)} (sample: {none_in_original[:10]})")
print(f"NONE in task_history: {len(none_in_history)} (sample: {none_in_history[:10]})")

json.dump({
    "total_files": total_files,
    "n_rungs_dist": n_rungs_dist,
    "len_mismatch": len_mismatch,
    "extra_key_files": extra_key_files,
    "none_in_original": none_in_original,
    "none_in_history": none_in_history,
}, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "_schema_probe_result.json"),"w"), default=list, indent=2)
