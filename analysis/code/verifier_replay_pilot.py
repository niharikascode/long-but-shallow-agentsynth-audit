"""Verifier-replay PILOT: 7 rungs, 10 calls. A feasibility check, not a result.

Goal
----
Confirm four things before any real sample is run:
  1. the stored screenshots can be extracted and belong to the right rung
  2. the released verifier prompt works as shipped
  3. responses parse
  4. the cost is acceptable

Faithfulness to the release
---------------------------
`utils.py:553-569` (generate_verifier) and `utils.py:274-321` (call_gpt) define
the call the authors disabled at `generate_and_save_traces_persona.py:38`:

  endpoint   POST https://api.openai.com/v1/responses   (NOT chat/completions)
  model      gpt-4.1-mini  (named in the commented-out line)
  system     SYS_VERIFIER, verbatim from prompts.py
  user       "Given the task {task}, and the screenshot history, is the agent
             successful?"  -- task and images only, NO action history
  params     temperature 1.0, truncation "auto"
  output     JSON with thoughts / "success rate" / success

None of that is rewritten here. Action history is recorded in the manifest for
the record but is not sent, because the released verifier does not send it.

Conditions (7 unique rungs, 10 calls)
-------------------------------------
  A  done=True,  original task          x4 rungs   -> expect mostly pass
  B  done=False, original task          x3 rungs   -> sanity floor, expect fail
  C  done=False, rewritten label        same 3     -> tests rewrite honesty

Usage
-----
  python verifier_replay_pilot.py                 # dry run: manifest + payload sizes
  python verifier_replay_pilot.py --smoke         # ONE call, inspect it
  python verifier_replay_pilot.py --execute       # the 10-call pilot
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, PIPELINE, RUNG_TEXT, ZIPDIR
import json, re, time, base64, zipfile, argparse, importlib.util, urllib.request, urllib.error
import pandas as pd, numpy as np

GEN = os.environ.get("AGENTSYNTH_SRC", os.path.join("AgentSynth", "agentsynth"))
OUTDIR = os.path.join(RESULTS, "verifier_pilot")
IMGDIR = os.path.join(OUTDIR, "images")
CACHE = os.path.join(OUTDIR, "cache.jsonl")
MANIFEST = os.path.join(OUTDIR, "manifest.json")
MODEL = "gpt-4.1-mini"
SEED = 20260916

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)

APPS = {"libreoffice writer": "writer", "libreoffice calc": "calc",
        "libreoffice impress": "impress", "gimp": "gimp", "thunderbird": "thunderbird",
        "vs code": "vscode", "visual studio code": "vscode", "terminal": "terminal",
        "chrome": "chrome", "firefox": "firefox"}


def sys_verifier():
    """Read SYS_VERIFIER out of the released prompts.py without importing it."""
    src = open(os.path.join(GEN, "prompts.py"), encoding="utf-8").read()
    m = re.search(r'SYS_VERIFIER\s*=\s*"""(.*?)"""', src, re.S)
    if not m:
        sys.exit("could not find SYS_VERIFIER in prompts.py")
    return m.group(1)


def app_of(text):
    t = (text or "").lower()
    for k, v in APPS.items():
        if k in t:
            return v
    return "other"


def parse_json_like_release(out):
    """The release's parse_json: fenced json block first, else the first object."""
    if not out:
        return None
    m = re.search(r"```json\s*(\{.*?\})\s*```", out, re.S) or re.search(r"\{.*?\}", out, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1) if m.lastindex else m.group(0))
    except Exception:
        return None


# ---------------------------------------------------------------- manifest
def build_manifest():
    rows = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            cmds = d.get("commands") or []
            for i in range(len(th)):
                rows.append(dict(family_id=d["family_id"], position=i + 1,
                                 orig=(tho[i] if i < len(tho) else "") or "", new=th[i] or "",
                                 n_cmds=len(cmds[i]) if i < len(cmds) and cmds[i] else 0,
                                 zip=d["zip"]))
    df = pd.DataFrame(rows).merge(
        pd.read_csv(AUDIT_CSV)[["family_id", "position", "done", "contaminated",
                                "severity", "is_none_replacement"]],
        on=["family_id", "position"])
    for c in ["done", "contaminated", "is_none_replacement"]:
        df[c] = df[c].astype(str) == "True"
    df["app"] = df.orig.map(app_of)

    rng = np.random.default_rng(SEED)
    picks = []

    # A: four done=True rungs, distinct families, apps and positions
    ok = df[df.done & (df.n_cmds >= 2) & (df.orig.str.len() > 40)]
    seen_app, seen_pos = set(), set()
    for _, r in ok.sample(frac=1, random_state=SEED).iterrows():
        if r.app in seen_app or r.position in seen_pos or r.app == "other":
            continue
        picks.append(dict(condition="A_done_true_original", family_id=int(r.family_id),
                          position=int(r.position), task_kind="original"))
        seen_app.add(r.app); seen_pos.add(int(r.position))
        if len(picks) == 4:
            break

    # B/C: one cosmetic, one partial, one total rewrite, no NONE collapses
    used_fams = {p["family_id"] for p in picks}
    for sev in ["cosmetic", "partial", "total"]:
        pool = df[(~df.done) & (df.severity == sev) & (~df.is_none_replacement)
                  & (~df.family_id.isin(used_fams)) & (df.n_cmds >= 2)
                  & (df.orig.str.len() > 40) & (df.new.str.len() > 40)]
        r = pool.sample(1, random_state=SEED).iloc[0]
        used_fams.add(int(r.family_id))
        for kind, cond in [("original", "B_done_false_original"),
                           ("rewritten", "C_done_false_rewritten")]:
            picks.append(dict(condition=cond, family_id=int(r.family_id),
                              position=int(r.position), task_kind=kind, severity=sev))

    man = []
    for p in picks:
        r = df[(df.family_id == p["family_id"]) & (df.position == p["position"])].iloc[0]
        man.append({**p, "app": r.app, "done": bool(r.done),
                    "severity": (r.severity if isinstance(r.severity, str) else None),
                    "n_commands": int(r.n_cmds), "zip": r.zip,
                    "task_original": r.orig, "task_rewritten": r.new,
                    "task_sent": r.orig if p["task_kind"] == "original" else r.new})
    return man


# ---------------------------------------------------------------- screenshots
def screenshots_for(family_id, position, zipname, save_png=False):
    """Pull one rung's screenshot list out of the trajectory zip."""
    with zipfile.ZipFile(os.path.join(ZIPDIR, zipname)) as z:
        d = json.loads(z.read(f"{family_id}.json").decode("utf-8", "replace"))
    shots = (d.get("screenshots") or [])
    if position - 1 >= len(shots):
        return [], {}
    imgs = shots[position - 1] or []
    meta = dict(n_images=len(imgs),
                b64_chars=[len(x) for x in imgs],
                n_commands_in_file=len((d.get("commands") or [[]])[position - 1] or []),
                task_history_in_file=(d.get("task_history") or [None] * position)[position - 1])
    if save_png and imgs:
        os.makedirs(IMGDIR, exist_ok=True)
        for k, b in enumerate(imgs):
            p = os.path.join(IMGDIR, f"fam{family_id}_rung{position}_{k:02d}.png")
            with open(p, "wb") as f:
                f.write(base64.b64decode(b))
        meta["saved_to"] = IMGDIR
    return imgs, meta


def select_images(imgs, policy):
    if policy == "all" or len(imgs) <= 3:
        return imgs, list(range(len(imgs)))
    idx = [0, len(imgs) // 2, len(imgs) - 1]
    return [imgs[i] for i in idx], idx


# ---------------------------------------------------------------- call
def user_prompt(task):
    """Verbatim from utils.py:555 (generate_verifier)."""
    return f"Given the task {task}, and the screenshot history, is the agent successful?"


def post_responses(body, api_key):
    """POST one Responses-API request, with the release's own endpoint shape.

    Shared by the verifier replay and the summarizer replay so both use one
    verified transport. Returns (text, usage, seconds, error, payload_bytes).
    """
    data = json.dumps(body).encode()
    req = urllib.request.Request("https://api.openai.com/v1/responses", data=data,
                                 headers={"Authorization": f"Bearer {api_key}",
                                          "Content-Type": "application/json"},
                                 method="POST")
    t0 = time.time()
    # transient transport errors (connection reset mid-upload, DNS blips) are
    # common on multi-megabyte image payloads, so retry those with backoff.
    # HTTP errors are refusals and are not retried.
    d, last = None, None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            return (None, {}, time.time() - t0,
                    f"HTTP {e.code}: {detail or e.reason}", len(data))
        except Exception as e:
            last = e
            if attempt < 3:
                wait = 5 * (2 ** attempt)
                print(f"    transport error ({type(e).__name__}), retrying in {wait}s")
                time.sleep(wait)
    if d is None:
        return (None, {}, time.time() - t0, f"{type(last).__name__}: {last}", len(data))

    text = None
    for item in d.get("output", []):
        for part in item.get("content", []) or []:
            if part.get("type") in ("output_text", "text") and part.get("text"):
                text = part["text"]
                break
        if text:
            break
    return text, d.get("usage", {}) or {}, time.time() - t0, None, len(data)


def call_verifier(task, imgs, api_key, model=MODEL):
    body = {
        "model": model, "temperature": 1.0, "truncation": "auto",
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": sys_verifier()}]},
            {"role": "user", "content": [
                {"type": "input_text", "text": user_prompt(task)},
                *[{"type": "input_image", "image_url": f"data:image/png;base64,{b}"}
                  for b in imgs]]},
        ],
    }
    return post_responses(body, api_key)


# ---------------------------------------------------------------- main
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--execute", action="store_true")
    a.add_argument("--smoke", action="store_true", help="one call only, printed in full")
    a.add_argument("--images", choices=["all", "three"], default="all")
    a.add_argument("--max-payload-mb", type=float, default=45.0)
    a.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    a.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    args = a.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    if os.path.exists(MANIFEST):
        man = json.load(open(MANIFEST, encoding="utf-8"))
        print(f"manifest: reusing {MANIFEST}")
    else:
        man = build_manifest()
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1)
        print(f"manifest: wrote {MANIFEST}")

    print(f"\n{'#':<3} {'condition':<26} {'fam/rung':<10} {'app':<11} {'sev':<9} {'sends':<10}")
    for i, m in enumerate(man, 1):
        print(f"{i:<3} {m['condition']:<26} {str(m['family_id'])+'/'+str(m['position']):<10} "
              f"{m['app']:<11} {str(m['severity']):<9} {m['task_kind']:<10}")

    # gather screenshots (first item's PNGs are written out for eyeballing)
    print("\nextracting screenshots ...")
    shots = {}
    for i, m in enumerate(man):
        k = (m["family_id"], m["position"])
        if k not in shots:
            imgs, meta = screenshots_for(m["family_id"], m["position"], m["zip"],
                                         save_png=(i == 0))
            sel, idx = select_images(imgs, args.images)
            mb = sum(len(x) for x in sel) / 1e6
            shots[k] = dict(imgs=sel, idx=idx, meta=meta, mb=mb)
            aligned = (meta.get("task_history_in_file") or "").strip() == m["task_rewritten"].strip()
            print(f"  fam {k[0]} rung {k[1]}: {meta['n_images']} images in file, "
                  f"sending {len(sel)}, ~{mb:.1f} MB payload, "
                  f"rung alignment {'OK' if aligned else 'MISMATCH'}")
            if not aligned:
                sys.exit("ABORT: the screenshots do not line up with the rung's label. "
                         "Fix indexing before spending anything.")

    if not (args.execute or args.smoke):
        tot = sum(v["mb"] for v in shots.values())
        print(f"\n--- DRY RUN, no API calls ---")
        print(f"images written for inspection: {IMGDIR}")
        print(f"total image payload across the 7 unique rungs: ~{tot:.1f} MB")
        print(f"system prompt: {len(sys_verifier())} chars, read from the released prompts.py")
        print("\nnext: --smoke for one call, then --execute for all 10")
        return

    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip().strip('"').strip("'")
    if not api_key:
        sys.exit("OPENAI_API_KEY is not set.")

    done = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            if r.get("raw") is not None:
                done[(r["condition"], r["family_id"], r["position"], r["task_kind"])] = r

    todo = man[:1] if args.smoke else man
    results = []
    for i, m in enumerate(todo, 1):
        key = (m["condition"], m["family_id"], m["position"], m["task_kind"])
        if key in done:
            print(f"[{i}/{len(todo)}] cached")
            results.append(done[key])
            continue
        s = shots[(m["family_id"], m["position"])]
        if s["mb"] > args.max_payload_mb:
            print(f"[{i}/{len(todo)}] SKIP, payload {s['mb']:.1f} MB over cap")
            continue
        print(f"[{i}/{len(todo)}] {m['condition']} fam {m['family_id']} rung {m['position']} "
              f"({len(s['imgs'])} images, {s['mb']:.1f} MB) ...", flush=True)
        text, usage, secs, err, nbytes = call_verifier(m["task_sent"], s["imgs"], api_key)
        if err:
            print(f"    FAILED: {err}")
            if args.smoke:
                sys.exit("smoke test failed; fix before spending more")
            continue
        parsed = parse_json_like_release(text) or {}
        rec = dict(condition=m["condition"], family_id=m["family_id"], position=m["position"],
                   task_kind=m["task_kind"], severity=m.get("severity"), app=m["app"],
                   n_images_sent=len(s["imgs"]), image_idx=s["idx"],
                   payload_bytes=nbytes, latency_s=round(secs, 2),
                   success=parsed.get("success"), success_rate=parsed.get("success rate"),
                   thoughts=parsed.get("thoughts"), parsed_ok=bool(parsed),
                   usage=usage, raw=text, model=MODEL)
        with open(CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        results.append(rec)
        print(f"    success={rec['success']} rate={rec['success_rate']} "
              f"tokens={usage.get('input_tokens')}/{usage.get('output_tokens')} "
              f"{secs:.1f}s")
        if args.smoke:
            print("\n--- SMOKE TEST, full response ---")
            print(f"task sent: {m['task_sent'][:300]}")
            print(f"\n{text}\n")
            print(f"usage: {usage}")
            print("\nCheck: does the reasoning describe THIS task and THESE screens?")
            return

    # ------------------------------------------------------------ report
    if not results:
        return
    df = pd.DataFrame(results)
    df["in_tok"] = df.usage.map(lambda u: (u or {}).get("input_tokens"))
    df["out_tok"] = df.usage.map(lambda u: (u or {}).get("output_tokens"))
    print("\n" + "=" * 100)
    print(f"{'condition':<26} {'fam/rung':<10} {'sev':<9} {'img':>4} {'success':<8} "
          f"{'rate':>6} {'in_tok':>8} {'out_tok':>8} {'sec':>6}")
    for _, r in df.iterrows():
        print(f"{r.condition:<26} {str(r.family_id)+'/'+str(r.position):<10} "
              f"{str(r.severity):<9} {r.n_images_sent:>4} {str(r.success):<8} "
              f"{str(r.success_rate):>6} {str(r.in_tok):>8} {str(r.out_tok):>8} "
              f"{r.latency_s:>6.1f}")
    tin, tout = df.in_tok.fillna(0).sum(), df.out_tok.fillna(0).sum()
    print("=" * 100)
    print(f"parsed cleanly: {int(df.parsed_ok.sum())}/{len(df)}   "
          f"tokens: {int(tin):,} in / {int(tout):,} out   "
          f"mean {tin/len(df):,.0f} in per call")
    if args.price_in and args.price_out:
        c = tin / 1e6 * args.price_in + tout / 1e6 * args.price_out
        print(f"cost at the rates you gave: ${c:.4f} for {len(df)} calls, "
              f"projected ${c/len(df)*150:.2f} for 150")
    else:
        print(f"projection for 150 calls at this average: {tin/len(df)*150:,.0f} input tokens, "
              f"{tout/len(df)*150:,.0f} output tokens")
        print("pass --price-in/--price-out (USD per 1M tokens) for a dollar estimate")
    json.dump(results, open(os.path.join(OUTDIR, "pilot_results.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(OUTDIR, 'pilot_results.json')}")
    print("Now read all 10 explanations by hand before deciding on the full run.")


if __name__ == "__main__":
    main()
