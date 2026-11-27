"""Full verifier-replay study: 150 judged calls plus a consistency subset.

Re-runs the per-subtask verifier the AgentSynth authors shipped but commented
out (`generate_and_save_traces_persona.py:38`), against the trajectories the
release already contains. The call path, prompt and parameters are IMPORTED
from verifier_replay_pilot.py, which is checked against the AgentSynth source
by test_verifier_pilot.py, so this script cannot drift from the release.

Design
------
  A  done=True,  original task        50 rungs   what share of self-reported
                                                 successes the verifier rejects
  B  done=False, original task        50 rungs   the floor: these exhausted the
                                                 budget and should fail
  C  done=False, rewritten label      same 50    does the rewrite pass a check
                                                 the intended task fails?
  R  repeats                          20 rungs x 2 extra calls

B and C share rungs, so every C result is paired with its own B result.

Sampling
--------
A is stratified by rung position. B/C are stratified by severity, over-sampling
cosmetic because the corpus holds only 41 of them. NONE collapses are excluded
throughout: there is no task in "NONE" to verify, and they are 17.6% of
rewrites, which the report states rather than hides.

Temperature is 1.0 in the release, so verdicts are stochastic. That is why R
exists: without it a rejection rate cannot be told apart from noise.

Usage
-----
  python verifier_replay_full.py                       # dry run: sample + cost
  python verifier_replay_full.py --execute             # the study
  python verifier_replay_full.py --execute --price-in 0.40 --price-out 1.60
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, RUNG_TEXT
import json, argparse, importlib.util, collections
import pandas as pd, numpy as np

_spec = importlib.util.spec_from_file_location(
    "pilot", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "verifier_replay_pilot.py"))
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)          # main() is guarded, nothing runs

OUTDIR = os.path.join(RESULTS, "verifier_full")
CACHE = os.path.join(OUTDIR, "cache.jsonl")
MANIFEST = os.path.join(OUTDIR, "manifest.json")
N_A, N_BC, N_REPEAT, REPEATS = 50, 50, 20, 3
SEED = 20260916


def build_manifest():
    rows = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            cmds = d.get("commands") or []
            for i in range(len(th)):
                rows.append(dict(family_id=d["family_id"], position=i + 1,
                                 orig=(tho[i] if i < len(tho) else "") or "",
                                 new=th[i] or "",
                                 n_cmds=len(cmds[i]) if i < len(cmds) and cmds[i] else 0,
                                 zip=d["zip"]))
    df = pd.DataFrame(rows).merge(
        pd.read_csv(AUDIT_CSV)[["family_id", "position", "done", "contaminated",
                                "severity", "is_none_replacement"]],
        on=["family_id", "position"])
    for c in ["done", "contaminated", "is_none_replacement"]:
        df[c] = df[c].astype(str) == "True"
    df["app"] = df.orig.map(pilot.app_of)
    # a verifiable rung needs a real task, at least one action, and images
    usable = df[(df.orig.str.len() > 30) & (df.n_cmds >= 1)]

    picks = []

    # ---- A: 50 done=True, stratified by rung position, distinct families
    a_pool = usable[usable.done]
    per_pos = N_A // 6
    chosen_fams = set()
    a_rows = []
    for pos in range(1, 7):
        sub = a_pool[(a_pool.position == pos) & (~a_pool.family_id.isin(chosen_fams))]
        take = sub.sample(min(per_pos, len(sub)), random_state=SEED + pos)
        chosen_fams |= set(take.family_id)
        a_rows.append(take)
    a = pd.concat(a_rows)
    if len(a) < N_A:                      # top up anywhere, still distinct families
        extra = a_pool[~a_pool.family_id.isin(chosen_fams)].sample(
            N_A - len(a), random_state=SEED)
        chosen_fams |= set(extra.family_id)
        a = pd.concat([a, extra])
    for _, r in a.iterrows():
        picks.append(dict(condition="A_done_true_original", family_id=int(r.family_id),
                          position=int(r.position), task_kind="original"))

    # ---- B/C: 50 done=False rungs, stratified by severity, no NONE collapses
    bc_pool = usable[(~usable.done) & (~usable.is_none_replacement)
                     & (usable.new.str.len() > 30)
                     & (~usable.family_id.isin(chosen_fams))]
    quota = {"cosmetic": 10, "partial": 20, "total": 20}
    bc_rows = []
    for sev, n in quota.items():
        # one rung per family, inside the stratum as well as across strata
        sub = bc_pool[(bc_pool.severity == sev)
                      & (~bc_pool.family_id.isin(chosen_fams))].drop_duplicates("family_id")
        take = sub.sample(min(n, len(sub)), random_state=SEED)
        chosen_fams |= set(take.family_id)
        bc_rows.append(take)
    bc = pd.concat(bc_rows)
    if len(bc) < N_BC:                    # cosmetic is scarce; refill from the rest
        extra = bc_pool[~bc_pool.family_id.isin(chosen_fams)].drop_duplicates(
            "family_id").sample(N_BC - len(bc), random_state=SEED + 1)
        chosen_fams |= set(extra.family_id)
        bc = pd.concat([bc, extra])
    for _, r in bc.iterrows():
        for kind, cond in [("original", "B_done_false_original"),
                           ("rewritten", "C_done_false_rewritten")]:
            picks.append(dict(condition=cond, family_id=int(r.family_id),
                              position=int(r.position), task_kind=kind))

    # ---- R: repeat 20 of the sampled calls, REPEATS-1 extra times each
    rng = np.random.default_rng(SEED)
    base = [p for p in picks]
    rep_idx = rng.choice(len(base), size=min(N_REPEAT, len(base)), replace=False)
    for i in rep_idx:
        for k in range(1, REPEATS):
            picks.append({**base[i], "repeat": k})

    # ---- materialise
    man = []
    for p in picks:
        r = df[(df.family_id == p["family_id"]) & (df.position == p["position"])].iloc[0]
        man.append({**p, "repeat": p.get("repeat", 0), "app": r.app, "done": bool(r.done),
                    "severity": (r.severity if isinstance(r.severity, str) else None),
                    "n_commands": int(r.n_cmds), "zip": r.zip,
                    "task_original": r.orig, "task_rewritten": r.new,
                    "task_sent": r.orig if p["task_kind"] == "original" else r.new})
    return man


def summarise(man):
    d = pd.DataFrame(man)
    base = d[d.repeat == 0]
    print(f"calls: {len(d)}  ({len(base)} distinct + {len(d) - len(base)} repeats)")
    print(f"unique rungs: {len(base.groupby(['family_id', 'position']))}")
    print("\nby condition:")
    for c, g in base.groupby("condition"):
        print(f"  {c:<26} {len(g):>3}")
    print("\ndone=True sample by rung position:",
          dict(base[base.condition.str.startswith('A')].position.value_counts().sort_index()))
    print("done=False sample by severity:    ",
          dict(base[base.condition.str.startswith('B')].severity.value_counts()))
    print("distinct families:", base.family_id.nunique(),
          "| NONE collapses included:", int(base.task_rewritten.str.strip().eq("NONE").sum()))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--execute", action="store_true")
    a.add_argument("--images", choices=["all", "three"], default="all")
    a.add_argument("--max-payload-mb", type=float, default=45.0)
    a.add_argument("--price-in", type=float, default=None)
    a.add_argument("--price-out", type=float, default=None)
    a.add_argument("--limit", type=int, default=None, help="stop after N new calls")
    a.add_argument("--preflight", action="store_true",
                   help="extract every sampled rung's screenshots and report real "
                        "payload sizes, token and cost projections. No API calls.")
    args = a.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    if os.path.exists(MANIFEST):
        man = json.load(open(MANIFEST, encoding="utf-8"))
        print(f"manifest: reusing {MANIFEST}")
    else:
        man = build_manifest()
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1)
        print(f"manifest: wrote {MANIFEST}")
    summarise(man)

    done = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            if r.get("raw") is not None:
                done[(r["condition"], r["family_id"], r["position"],
                      r["task_kind"], r.get("repeat", 0))] = r
    todo = [m for m in man
            if (m["condition"], m["family_id"], m["position"],
                m["task_kind"], m["repeat"]) not in done]
    print(f"\ncached: {len(done)}   still to call: {len(todo)}")

    if args.preflight:
        print("\n--- PREFLIGHT: measuring the real sample, no API calls ---")
        rows = []
        uniq_m = {(m["family_id"], m["position"]): m for m in man}
        calls_at = collections.Counter((m["family_id"], m["position"]) for m in man)
        for i, (k, m) in enumerate(sorted(uniq_m.items()), 1):
            imgs, meta = pilot.screenshots_for(m["family_id"], m["position"], m["zip"])
            sel, _ = pilot.select_images(imgs, args.images)
            rows.append(dict(family_id=k[0], position=k[1], n_images=len(sel),
                             mb=sum(len(x) for x in sel) / 1e6,
                             aligned=(meta.get("task_history_in_file") or "").strip()
                                     == m["task_rewritten"].strip(),
                             calls=calls_at[k]))
            if i % 20 == 0:
                print(f"  {i}/{len(uniq_m)} rungs scanned", flush=True)
        r = pd.DataFrame(rows)
        tok = (r.n_images * 2400 * r.calls)      # pilot: ~2,400 input tokens per screenshot
        print(f"\nrungs: {len(r)}   misaligned: {int((~r.aligned).sum())}")
        print(f"images per rung: min {r.n_images.min()}, median {r.n_images.median():.0f}, "
              f"max {r.n_images.max()}")
        print(f"payload MB per call: min {r.mb.min():.1f}, median {r.mb.median():.1f}, "
              f"max {r.mb.max():.1f}")
        over = r[r.mb > args.max_payload_mb]
        print(f"rungs over the {args.max_payload_mb:.0f} MB cap (would be SKIPPED): {len(over)}")
        if len(over):
            print(over[["family_id", "position", "n_images", "mb"]].to_string(index=False))
        print(f"\ntotal images sent across {int(r.calls.sum())} calls: "
              f"{int((r.n_images * r.calls).sum()):,}")
        print(f"projected input tokens: {int(tok.sum()):,}")
        if args.price_in and args.price_out:
            est = (tok.sum() / 1e6 * args.price_in
                   + int(r.calls.sum()) * 220 / 1e6 * args.price_out)
            print(f"projected cost: ${est:.2f}")
        print(f"projected wall time at ~20 s/call: {int(r.calls.sum()) * 20 / 60:.0f} minutes")
        return

    if not args.execute:
        print("\n--- DRY RUN, no API calls ---")
        uniq = {(m["family_id"], m["position"]) for m in todo}
        print(f"unique rungs whose screenshots must be extracted: {len(uniq)}")
        print("pilot measured ~2,400 input tokens per 1920x1080 screenshot and")
        print("~19,000 input tokens per 10-image call, so budget accordingly.")
        print("\nrun with --execute (add --price-in/--price-out for a dollar figure)")
        return

    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip().strip('"').strip("'")
    if not api_key:
        sys.exit("OPENAI_API_KEY is not set.")

    shots, cost_in, cost_out, made, failed = {}, 0, 0, 0, 0
    for i, m in enumerate(todo, 1):
        if args.limit and made >= args.limit:
            print(f"stopping at --limit {args.limit}")
            break
        k = (m["family_id"], m["position"])
        if k not in shots:
            imgs, meta = pilot.screenshots_for(m["family_id"], m["position"], m["zip"])
            if (meta.get("task_history_in_file") or "").strip() != m["task_rewritten"].strip():
                sys.exit(f"ABORT: screenshots misaligned for family {k[0]} rung {k[1]}")
            sel, idx = pilot.select_images(imgs, args.images)
            shots[k] = dict(imgs=sel, idx=idx, mb=sum(len(x) for x in sel) / 1e6)
        s = shots[k]
        if s["mb"] > args.max_payload_mb:
            print(f"[{i}/{len(todo)}] SKIP {k} payload {s['mb']:.1f} MB")
            continue
        text, usage, secs, err, nbytes = pilot.call_verifier(m["task_sent"], s["imgs"], api_key)
        made += 1
        if err:
            failed += 1
            print(f"[{i}/{len(todo)}] FAILED {k}: {err}")
            if failed >= 5:
                sys.exit("ABORT: 5 failures; nothing further attempted.")
            continue
        failed = 0
        parsed = pilot.parse_json_like_release(text) or {}
        rec = dict(condition=m["condition"], family_id=m["family_id"], position=m["position"],
                   task_kind=m["task_kind"], repeat=m["repeat"], severity=m.get("severity"),
                   app=m["app"], n_images_sent=len(s["imgs"]), image_idx=s["idx"],
                   payload_bytes=nbytes, latency_s=round(secs, 2),
                   success=parsed.get("success"), success_rate=parsed.get("success rate"),
                   thoughts=parsed.get("thoughts"), parsed_ok=bool(parsed),
                   usage=usage, raw=text, model=pilot.MODEL)
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cost_in += int(usage.get("input_tokens", 0) or 0)
        cost_out += int(usage.get("output_tokens", 0) or 0)
        if made % 10 == 0 or made == 1:
            msg = (f"[{i}/{len(todo)}] {made} calls, "
                   f"{cost_in:,} in / {cost_out:,} out tokens")
            if args.price_in and args.price_out:
                msg += (f", ${cost_in/1e6*args.price_in + cost_out/1e6*args.price_out:.3f}")
            print(msg, flush=True)

    print(f"\nnew calls: {made}   tokens: {cost_in:,} in / {cost_out:,} out")
    if args.price_in and args.price_out:
        print(f"cost this run: "
              f"${cost_in/1e6*args.price_in + cost_out/1e6*args.price_out:.3f}")
    print(f"cache: {CACHE}")
    print("score it with:  python score_verifier_replay.py")


if __name__ == "__main__":
    main()
