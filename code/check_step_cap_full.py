# check_step_cap_full.py
# Full-corpus version of check_step_cap.py: tests check_1.md "Insight 1"
# (done=False rungs are step-cap-censored, not genuine capability failures)
# across every task family in trajectory/{100,200,...,1000}/, not just 1-100.
#
# For every rung (task_level) of every family we record len(commands) and done,
# then compute:
#   step_cap_hit_rate = P(len(commands) == max_cap | done == False)
# plus the full step-count distributions split by done/not-done, and whether
# the cap is a single constant across the whole corpus.
#
# Run: python3 check_step_cap_full.py [trajectory_dir] [result_txt_path]
#   defaults: trajectory_dir = ../trajectory ; result_txt_path = ../../result.txt

import json, os, sys, glob
from collections import Counter

TRAJ_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth", "trajectory")
RESULT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "step_cap_check.txt")

def main():
    subdirs = sorted(
        [d for d in glob.glob(os.path.join(TRAJ_DIR, "*"))
         if os.path.isdir(d) and os.path.basename(d).isdigit()],
        key=lambda p: int(os.path.basename(p))
    )
    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"[scan] {len(subdirs)} trajectory folders: "
         f"{[os.path.basename(d) for d in subdirs]}")

    rungs = []  # (family_idx, rung_idx, n_commands, n_actions, done)
    bad = []
    n_files = 0
    for sd in subdirs:
        files = sorted(
            glob.glob(os.path.join(sd, "*.json")),
            key=lambda p: int(os.path.basename(p).split(".")[0])
        )
        n_files += len(files)
        for fp in files:
            fam = int(os.path.basename(fp).split(".")[0])
            try:
                d = json.load(open(fp))
            except Exception as e:
                bad.append((os.path.basename(sd), fam, str(e)))
                continue
            cmds = d.get("commands", [])
            acts = d.get("actions", [])
            dones = d.get("done", [])
            n = len(dones)
            if not (len(cmds) == n and len(acts) == n):
                bad.append((os.path.basename(sd), fam,
                             f"length mismatch: commands={len(cmds)} actions={len(acts)} done={n}"))
            for i in range(n):
                n_cmd = len(cmds[i]) if i < len(cmds) else None
                n_act = len(acts[i]) if i < len(acts) else None
                rungs.append((os.path.basename(sd), fam, i, n_cmd, n_act, dones[i]))

    emit(f"[scan] {n_files} json files parsed")
    if bad:
        emit(f"[warn] {len(bad)} files with issues (showing up to 10): {bad[:10]}")

    total = len(rungs)
    n_done = sum(1 for r in rungs if r[5] is True)
    n_fail = sum(1 for r in rungs if r[5] is False)
    n_other = total - n_done - n_fail
    emit(f"\n[rungs] total={total}  done=True={n_done}  done=False={n_fail}  other/null={n_other}")

    fail_cmd_counts = Counter(r[3] for r in rungs if r[5] is False)
    done_cmd_counts = Counter(r[3] for r in rungs if r[5] is True)
    emit(f"\n[commands per rung | done=False] {dict(sorted(fail_cmd_counts.items()))}")
    emit(f"[commands per rung | done=True]  {dict(sorted(done_cmd_counts.items()))}")

    if fail_cmd_counts:
        max_cap = max(fail_cmd_counts.keys())
        at_cap = fail_cmd_counts.get(max_cap, 0)
        rate = at_cap / n_fail if n_fail else float("nan")
        emit(f"\n[cap] inferred max_cap (commands) = {max_cap}")
        emit(f"[cap] step_cap_hit_rate = P(len(commands)==max_cap | done==False) "
             f"= {at_cap}/{n_fail} = {rate:.4f}")
    else:
        max_cap = None
        emit("\n[cap] no done=False rungs found")

    caps_seen = sorted(set(r[3] for r in rungs if r[5] is False))
    emit(f"[cap] distinct command-counts among done=False rungs: {caps_seen}")

    max_done_cmd = max((r[3] for r in rungs if r[5] is True), default=None)
    emit(f"[cap] max commands among done=True rungs: {max_done_cmd}")

    violations = [r for r in rungs if r[5] is True and max_cap is not None and r[3] == max_cap]
    emit(f"[cap] done=True rungs that ALSO sit at the inferred cap: {len(violations)}"
         + (f" e.g. {violations[:10]}" if violations else ""))

    # done_true_10: rungs that are marked done=True *and* also used exactly 10
    # commands (i.e. "succeeded" right at the cap boundary). If the cap is a
    # true hard budget, these should be rare/absent — if they exist, it means
    # done=True rungs CAN reach 10 commands, so the done=False<->cap=10
    # equivalence found above is not a strict boundary after all.
    done_true_10 = [r for r in rungs if r[5] is True and r[3] == 10]
    rate_true_10 = len(done_true_10) / n_done if n_done else float("nan")
    emit(f"\n[done_true_10] rungs with done==True AND len(commands)==10: "
         f"{len(done_true_10)}/{n_done} ({rate_true_10:.4f})")
    if done_true_10:
        emit(f"[done_true_10] entries (folder, family, rung_idx, n_commands, n_actions, done): "
             f"{done_true_10[:20]}")
    else:
        emit("[done_true_10] none found — success and hitting the cap are mutually exclusive "
             "in this corpus")

    # per-source-folder breakdown, to check the cap is constant across the whole corpus
    emit("\n[per-folder] folder: n_rungs done_false step_cap_hit_rate max_cap_seen done_true_10")
    by_folder = {}
    for sdname, fam, i, ncmd, nact, done in rungs:
        by_folder.setdefault(sdname, {"n": 0, "fail_counts": Counter(), "done_true_10": 0})
        by_folder[sdname]["n"] += 1
        if done is False:
            by_folder[sdname]["fail_counts"][ncmd] += 1
        if done is True and ncmd == 10:
            by_folder[sdname]["done_true_10"] += 1
    for sdname in sorted(by_folder, key=lambda s: int(s)):
        info = by_folder[sdname]
        fc = info["fail_counts"]
        nfail_f = sum(fc.values())
        if fc:
            cap_f = max(fc.keys())
            hit_f = fc[cap_f] / nfail_f if nfail_f else float("nan")
        else:
            cap_f, hit_f = None, float("nan")
        emit(f"  {sdname:>5}: n_rungs={info['n']:<5} done_false={nfail_f:<5} "
             f"step_cap_hit_rate={hit_f:.4f}  max_cap_seen={cap_f}  "
             f"done_true_10={info['done_true_10']}")

    json_out = {
        "total_rungs": total,
        "n_done_true": n_done,
        "n_done_false": n_fail,
        "fail_cmd_counts": dict(sorted(fail_cmd_counts.items())),
        "done_cmd_counts": dict(sorted(done_cmd_counts.items())),
        "inferred_max_cap": max_cap,
        "step_cap_hit_rate": (
            fail_cmd_counts.get(max_cap, 0) / n_fail if max_cap is not None and n_fail else None
        ),
        "max_done_true_commands": max_done_cmd,
        "done_true_10_count": len(done_true_10),
        "done_true_10_rate": rate_true_10 if n_done else None,
        "done_true_10_entries": done_true_10,
        "bad_files": bad,
    }
    json_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "_step_cap_check_full.json")
    json.dump(json_out, open(json_path, "w"), indent=2)
    emit(f"\n[write] {json_path}")

    with open(RESULT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[write] {RESULT_PATH}")

if __name__ == "__main__":
    main()
