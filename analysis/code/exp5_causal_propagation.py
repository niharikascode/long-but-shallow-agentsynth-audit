"""E10: causal test of propagation - regenerate official instructions from the
INTENDED history instead of the rewritten one.

Why this exists
---------------
E2 measures lexical carryover: rewrite-introduced words reappearing in later
official instructions. That is observational. The stronger question
is counterfactual: would the official instruction have been different if the
pipeline had never rewritten the label?

The release answers it, because it tells us exactly how an official instruction
is built (`generate_and_save_traces_persona.py:169-171`):

    task_levels[0] = task_history[0]
    for i in 2..n:  task_levels[i-1] = generate_summary(task_history[:i],
                                                        screenshots[i-1][-1])

and `utils.py:523-536` defines generate_summary: system SYS_TASK_SUMMARY, the
user prompt below, ONE image, `call_gpt` default model `gpt-4.1`, temperature
1.0, truncation auto, Responses API.

Arms, per sampled family, at a chosen level i
---------------------------------------------
  REPLAY          generate_summary(task_history[:i], img)           fidelity control
  COUNTERFACTUAL  generate_summary(task_history_original[:i], img)  the causal arm
  (repeats)       BOTH arms again, because temperature is 1.0, which gives a
                  same-arm noise floor for each arm separately

Sample: 50 families at rung 6, 30 whose prefix contains a TOTAL rewrite and 20
whose worst is PARTIAL. Cosmetic-only families are excluded (1 of 615 eligible).

REPLAY is the control that makes the experiment interpretable: if replaying the
released history does not reproduce the released instruction, no conclusion can
be drawn from the counterfactual arm either.

Usage
-----
  python exp5_causal_propagation.py                  # dry run, sample + prompts
  python exp5_causal_propagation.py --execute --price-in 2.00 --price-out 8.00
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, re, argparse, importlib.util, collections
import pandas as pd, numpy as np

_spec = importlib.util.spec_from_file_location(
    "pilot", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "verifier_replay_pilot.py"))
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)

GEN = pilot.GEN
OUTDIR = os.path.join(RESULTS, "causal_propagation")
CACHE = os.path.join(OUTDIR, "cache.jsonl")
MANIFEST = os.path.join(OUTDIR, "manifest.json")
MODEL = "gpt-4.1"          # call_gpt's default, which generate_summary uses
LEVEL = 6                  # the rung the paper says is most often quoted
N_FAM, N_REPEAT, REPEATS = 50, 10, 3
SEED = 20260920


def sys_task_summary():
    src = open(os.path.join(GEN, "prompts.py"), encoding="utf-8").read()
    m = re.search(r'SYS_TASK_SUMMARY\s*=\s*"""(.*?)"""', src, re.S)
    if not m:
        sys.exit("SYS_TASK_SUMMARY not found in prompts.py")
    return m.group(1)


def user_prompt(history):
    """Verbatim from utils.py:525 (generate_summary)."""
    return (f"Given the subtasks history {history} and the final screenshot, what "
            f"would be a single task description that will be accomplished by "
            f"performing these subtasks in the given sequence?")


def call_summary(history, img_b64, api_key):
    """generate_summary's call, reusing the verified transport from the pilot."""
    payload_imgs = [img_b64]
    body = {
        "model": MODEL, "temperature": 1.0, "truncation": "auto",
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": sys_task_summary()}]},
            {"role": "user", "content": [
                {"type": "input_text", "text": user_prompt(history)},
                *[{"type": "input_image", "image_url": f"data:image/png;base64,{b}"}
                  for b in payload_imgs]]},
        ],
    }
    return pilot.post_responses(body, api_key)


def build_manifest():
    fams, rows = {}, []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            fams[d["family_id"]] = d
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            for i in range(len(th)):
                rows.append(dict(family_id=d["family_id"], position=i + 1, zip=d["zip"]))
    df = pd.DataFrame(rows).merge(
        pd.read_csv(AUDIT_CSV)[["family_id", "position", "contaminated", "severity",
                                "is_none_replacement"]],
        on=["family_id", "position"])
    df["contaminated"] = df.contaminated.astype(str) == "True"
    df["is_none_replacement"] = df.is_none_replacement.astype(str) == "True"

    # families whose rung-6 instruction is downstream of a real rewrite:
    # at least one contaminated rung before level 6, no NONE collapse (there is
    # no intended-vs-rewritten contrast when the rewrite is the string "NONE"),
    # and a full six-rung history
    ok = []
    for fid, g in df.groupby("family_id"):
        d = fams[fid]
        th, tho = d["task_history"] or [], d["task_history_original"] or []
        if len(th) < LEVEL or len(tho) < LEVEL:
            continue
        sub = g[g.position <= LEVEL]
        if not sub.contaminated.any() or sub.is_none_replacement.any():
            continue
        if any(not (s or "").strip() for s in th[:LEVEL] + tho[:LEVEL]):
            continue
        worst = ("total" if (sub.severity == "total").any()
                 else "partial" if (sub.severity == "partial").any() else "cosmetic")
        ok.append(dict(family_id=int(fid), worst_severity=worst,
                       n_contaminated=int(sub.contaminated.sum()), zip=g.zip.iloc[0]))
    pool = pd.DataFrame(ok)

    # Stratify by the worst rewrite severity in the prefix. Cosmetic-only
    # families are dropped: a family qualifies only if EVERY rewrite in its six
    # rungs is cosmetic, and exactly 1 of 615 eligible families does, so the
    # stratum could only ever be n=1.
    quota = {"total": 30, "partial": 20}
    picks = []
    for sev, n in quota.items():
        s = pool[pool.worst_severity == sev]
        picks.append(s.sample(min(n, len(s)), random_state=SEED))
    sel = pd.concat(picks)
    if len(sel) < N_FAM:
        extra = pool[~pool.family_id.isin(sel.family_id)].sample(
            N_FAM - len(sel), random_state=SEED + 1)
        sel = pd.concat([sel, extra])

    man = []
    for _, r in sel.iterrows():
        d = fams[int(r.family_id)]
        man.append(dict(family_id=int(r.family_id), level=LEVEL, zip=r.zip,
                        worst_severity=r.worst_severity,
                        n_contaminated=int(r.n_contaminated),
                        history_rewritten=(d["task_history"] or [])[:LEVEL],
                        history_original=(d["task_history_original"] or [])[:LEVEL],
                        released_instruction=(d.get("task_levels") or [""] * LEVEL)[LEVEL - 1]))
    rng = np.random.default_rng(SEED)
    for i in rng.choice(len(man), size=min(N_REPEAT, len(man)), replace=False):
        for k in range(1, REPEATS):
            man.append({**man[int(i)], "repeat": k})
    for m in man:
        m.setdefault("repeat", 0)
    return man


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--execute", action="store_true")
    a.add_argument("--price-in", type=float, default=None)
    a.add_argument("--price-out", type=float, default=None)
    a.add_argument("--limit", type=int, default=None)
    args = a.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    if os.path.exists(MANIFEST):
        man = json.load(open(MANIFEST, encoding="utf-8"))
        print(f"manifest: reusing {MANIFEST}")
    else:
        man = build_manifest()
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1)
        print(f"manifest: wrote {MANIFEST}")

    base = [m for m in man if m["repeat"] == 0]
    print(f"families: {len(base)}   severity of worst rewrite in prefix: "
          f"{dict(collections.Counter(m['worst_severity'] for m in base))}")
    print(f"calls: {2*len(man)}  ({len(man)} items x 2 arms, "
          f"{len(man)-len(base)} of them repeats)")

    if not args.execute:
        m = base[0]
        print("\n--- DRY RUN, no API calls ---")
        print(f"model {MODEL}, temperature 1.0 (generate_summary's own settings)")
        print(f"\nexample family {m['family_id']}, level {m['level']}")
        print("REPLAY prompt (truncated):")
        print("   " + user_prompt(m["history_rewritten"])[:400])
        print("\nCOUNTERFACTUAL prompt (truncated):")
        print("   " + user_prompt(m["history_original"])[:400])
        print("\nreleased instruction:")
        print("   " + (m["released_instruction"] or "")[:300])
        print("\nrun with --execute (add --price-in/--price-out for a cost figure)")
        return

    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip().strip('"').strip("'")
    if not api_key:
        sys.exit("OPENAI_API_KEY is not set.")

    done = set()
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            if r.get("raw") is not None:
                done.add((r["family_id"], r["arm"], r.get("repeat", 0)))

    tin = tout = made = fails = 0
    imgs = {}
    for idx, m in enumerate(man, 1):
        if args.limit and made >= args.limit:
            print("stopping at --limit")
            break
        fid = m["family_id"]
        if fid not in imgs:
            shots, _ = pilot.screenshots_for(fid, m["level"], m["zip"])
            if not shots:
                print(f"  family {fid}: no screenshots at level {m['level']}, skipped")
                imgs[fid] = None
            else:
                imgs[fid] = shots[-1]          # the final screenshot of that rung
        if imgs[fid] is None:
            continue
        for arm, hist in [("replay", m["history_rewritten"]),
                          ("counterfactual", m["history_original"])]:
            if (fid, arm, m["repeat"]) in done:
                continue
            text, usage, secs, err, _ = call_summary(hist, imgs[fid], api_key)
            made += 1
            if err:
                fails += 1
                print(f"  [{idx}/{len(man)}] {fid} {arm} FAILED: {err}")
                if fails >= 5:
                    sys.exit("ABORT: 5 failures in a row")
                continue
            fails = 0
            parsed = pilot.parse_json_like_release(text) or {}
            rec = dict(family_id=fid, level=m["level"], arm=arm, repeat=m["repeat"],
                       worst_severity=m["worst_severity"],
                       n_contaminated=m["n_contaminated"],
                       task=parsed.get("task"), thoughts=parsed.get("thoughts"),
                       parsed_ok=bool(parsed.get("task")), raw=text, usage=usage,
                       latency_s=round(secs, 2), model=MODEL,
                       released_instruction=m["released_instruction"])
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done.add((fid, arm, m["repeat"]))
            tin += int((usage or {}).get("input_tokens", 0) or 0)
            tout += int((usage or {}).get("output_tokens", 0) or 0)
        if made and made % 20 == 0:
            msg = f"[{idx}/{len(man)}] {made} calls, {tin:,} in / {tout:,} out"
            if args.price_in and args.price_out:
                msg += f", ${tin/1e6*args.price_in + tout/1e6*args.price_out:.3f}"
            print(msg, flush=True)

    print(f"\nnew calls: {made}   tokens {tin:,} in / {tout:,} out")
    if args.price_in and args.price_out:
        print(f"cost this run: ${tin/1e6*args.price_in + tout/1e6*args.price_out:.3f}")
    print(f"cache: {CACHE}")
    print("score it with:  python score_causal_propagation.py")


if __name__ == "__main__":
    main()
