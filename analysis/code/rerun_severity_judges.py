"""Corrected LLM-as-judge run for the contamination-severity classifier.

What was wrong in round 1
-------------------------
`validate_audit.py:224` built the judge prompt from `task_history_preview` and
`task_history_original_preview`, which `audit_pipeline.py:864-865` truncates to
80 characters, while the classifier being validated scored the FULL label text.
Judge and classifier were shown different evidence on 97% of items.

What this script does
---------------------
Re-runs the same judges, same rubric, same models, temperature 0, blind to the
automated label, on the SAME items, under two views:

    full     the corrected condition: complete label text
    preview  round 1 reproduced exactly, first 80 characters

Running both in one design measures the truncation effect directly instead of
inferring it: for each model, the same item is judged twice, so a paired test
says whether seeing the full text changes that judge's mind.

Safety
------
Dry run by default: builds every prompt, estimates cost, makes no API calls.
Pass --execute to call the API. Responses are cached to disk, so a re-run costs
nothing and an interrupted run resumes. --max-cost aborts if the bill exceeds a
cap (default $2).

Usage
-----
    python rerun_severity_judges.py                   # dry run, no network
    python rerun_severity_judges.py --execute         # round-1 items (n=39)
    python rerun_severity_judges.py --execute --items pack   # round-2 pack (n=119)

Outputs: results/severity_judges_v2.json, results/severity_judges_cache.jsonl
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, PACK, PKG, AUDIT_CSV, PIPELINE, RUNG_TEXT
import json, csv, re, time, argparse, importlib.util, urllib.request, urllib.error
from collections import Counter
import pandas as pd

MODELS = ["openai/gpt-5-mini", "google/gemini-2.5-flash"]
VIEWS = ["full", "preview"]
PREVIEW_CHARS = 80          # matches audit_pipeline.py:864-865
RUBRIC = os.path.join(PKG, "data", "audit_validation_rubric.json")
ROUND1 = os.path.join(PKG, "data", "blinded_sample_contamination_severity.csv")
HUMAN_DIR = os.path.join(PKG, "data", "human-annotated")
CACHE = os.path.join(RESULTS, "severity_judges_cache.jsonl")
OUT = os.path.join(RESULTS, "severity_judges_v2.json")

spec = importlib.util.spec_from_file_location("ap", PIPELINE)
ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)


# ---------------------------------------------------------------- data
def bucket(sim):
    """The classifier's thresholds, from audit_pipeline.py."""
    return "cosmetic" if sim > 0.70 else ("total" if sim < 0.30 else "partial")


def load_items(which):
    full = []
    with open(RUNG_TEXT, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            th, tho = d["task_history"] or [], d["task_history_original"] or []
            for i in range(len(th)):
                full.append(dict(family_id=d["family_id"], position=i + 1,
                                 orig=(tho[i] if i < len(tho) else "") or "",
                                 new=th[i] or ""))
    full = pd.DataFrame(full)
    aud = pd.read_csv(AUDIT_CSV)[["family_id", "position", "contaminated",
                                  "combined_sim", "severity"]]

    if which == "round1":
        keys = pd.read_csv(ROUND1)[["family_id", "position"]]
    else:
        k = pd.read_csv(os.path.join(PACK, "severity_round2_key.csv"))
        keys = k[k.stratum != "C_clean_control"][["family_id", "position"]]

    m = keys.merge(full, on=["family_id", "position"], validate="one_to_one") \
            .merge(aud, on=["family_id", "position"], validate="one_to_one")
    m["cls_full"] = m.severity
    m["sim_preview"] = m.apply(
        lambda r: ap.combined_similarity(r.orig[:PREVIEW_CHARS], r.new[:PREVIEW_CHARS]), axis=1)
    m["cls_preview"] = m.sim_preview.map(bucket)
    return m


def render(row, view):
    """The user message. `preview` reproduces round 1 byte for byte."""
    if view == "preview":
        o, n = row.orig[:PREVIEW_CHARS], row.new[:PREVIEW_CHARS]
    else:
        o, n = row.orig, row.new
    return f"Original: {o}\n\nRewritten: {n}"


# ---------------------------------------------------------------- api
ENDPOINTS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}
# round 1 addressed models through OpenRouter; direct OpenAI uses bare names
MODEL_ALIASES = {"openai/gpt-5-mini": "gpt-5-mini", "openai/gpt-5.1": "gpt-5.1"}


def build_body(provider, model, system_prompt, user_content, max_tokens):
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}]
    if provider == "openai":
        # the GPT-5 family rejects `temperature` and `max_tokens` on
        # chat/completions; it takes max_completion_tokens and reasoning_effort
        return {"model": MODEL_ALIASES.get(model, model), "messages": msgs,
                "max_completion_tokens": max_tokens, "reasoning_effort": "low"}
    return {"model": model, "messages": msgs, "max_tokens": max_tokens,
            "reasoning": {"effort": "low"}, "temperature": 0}


def headers_for(provider, api_key):
    h = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if provider == "openrouter":
        h["HTTP-Referer"] = "https://localhost/agentsynth-audit"
        h["X-Title"] = "AgentSynth audit validation"
    return h


def call(model, system_prompt, user_content, api_key, max_tokens=2000,
         provider="openrouter"):
    body = build_body(provider, model, system_prompt, user_content, max_tokens)
    req = urllib.request.Request(ENDPOINTS[provider], data=json.dumps(body).encode(),
                                 headers=headers_for(provider, api_key), method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                d = json.loads(resp.read())
                usage = d.get("usage", {}) or {}
                cost = float(usage.get("cost", 0) or 0)      # OpenRouter only
                return (d["choices"][0]["message"]["content"],
                        cost, usage)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            print(f"    HTTP {e.code} ({model}): {detail or e.reason}")
            if e.code in (400, 401, 402, 403, 404):
                return None, 0.0, {}
            time.sleep(3)
        except Exception as e:
            print(f"    retry {attempt} ({model}): {e}")
            time.sleep(3)
    return None, 0.0, {}


def check_key(api_key, provider="openrouter"):
    """Verify credentials before spending a sweep on them."""
    if provider == "openai":
        req = urllib.request.Request(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                ids = {m["id"] for m in json.loads(resp.read()).get("data", [])}
            print("  key accepted by OpenAI")
            for want in ["gpt-5-mini"]:
                print(f"    {want} available: {want in ids}")
            return True, {"models": sorted(i for i in ids if i.startswith('gpt-5'))[:8]}
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            print(f"  key REJECTED: HTTP {e.code} {e.reason}  {body}")
            return False, {}
        except Exception as e:
            print(f"  could not reach OpenAI: {e}")
            return False, {}

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {api_key}"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            d = json.loads(resp.read()).get("data", {})
        print("  key accepted by OpenRouter")
        for k in ["label", "usage", "limit", "limit_remaining", "is_free_tier"]:
            if k in d:
                print(f"    {k}: {d[k]}")
        rem = d.get("limit_remaining")
        if rem is not None and rem <= 0:
            print("  FATAL: this key has no spend headroom left (limit_remaining <= 0). "
                  "Raise the key limit, top up, or use a different key.")
            return False, d
        return True, d
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        print(f"  key REJECTED: HTTP {e.code} {e.reason}  {body}")
        return False, {}
    except Exception as e:
        print(f"  could not reach OpenRouter: {e}")
        return False, {}


def parse_label(content):
    if not content:
        return None
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None
    try:
        lab = json.loads(m.group(0)).get("label")
    except Exception:
        return None
    lab = str(lab).strip().lower() if lab is not None else None
    return lab if lab in {"cosmetic", "partial", "total"} else None


def load_cache():
    """Load cached answers, IGNORING failed calls.

    A failed call (raw is None, e.g. a bad API key or a timeout) must not be
    treated as done, or a resume would skip it forever and it would silently
    count as a parse failure in the results.
    """
    if not os.path.exists(CACHE):
        return {}, 0
    out, dead = {}, 0
    with open(CACHE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("raw") is None:
                dead += 1
                continue
            out[(r["model"], r["view"], r["family_id"], r["position"])] = r
    return out, dead


def append_cache(rec):
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- stats
def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in set(a) | set(b))
    return None if pe >= 0.999 else (po - pe) / (1 - pe)


def mcnemar_exact(a, b, truth):
    """Paired test: does switching view change agreement with `truth`?"""
    from scipy import stats
    n01 = sum(1 for x, y, t in zip(a, b, truth) if x != t and y == t)
    n10 = sum(1 for x, y, t in zip(a, b, truth) if x == t and y != t)
    p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if (n01 + n10) else 1.0
    return dict(view_b_better=n01, view_a_better=n10, p=p)


def confusion(pred, truth, cats=("cosmetic", "partial", "total")):
    return {t: {p: sum(1 for x, y in zip(pred, truth) if y == t and x == p) for p in cats}
            for t in cats}


# ---------------------------------------------------------------- main
def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--execute", action="store_true", help="actually call the API")
    ap_.add_argument("--items", choices=["round1", "pack"], default="round1")
    ap_.add_argument("--views", default="full,preview")
    ap_.add_argument("--models", default=",".join(MODELS))
    ap_.add_argument("--max-cost", type=float, default=2.0)
    ap_.add_argument("--provider", choices=["openrouter", "openai"], default="openrouter",
                     help="openrouter reproduces round 1; openai calls OpenAI directly "
                          "(gpt-5-mini only, so a single judge)")
    ap_.add_argument("--check-key", action="store_true",
                     help="only verify the API key and exit, no judging")
    args = ap_.parse_args()

    views = [v for v in args.views.split(",") if v]
    models = [m for m in args.models.split(",") if m]
    if args.provider == "openai" and args.models == ",".join(MODELS):
        models = ["openai/gpt-5-mini"]          # the only round-1 judge OpenAI serves
        print("provider=openai: running gpt-5-mini only "
              "(gemini-2.5-flash is not an OpenAI model), so ONE judge, not two.")
    items = load_items(args.items)
    rubric = json.load(open(RUBRIC, encoding="utf-8"))
    prompt = rubric["targets"]["contamination_severity"]["annotator_prompt"]

    n_calls = len(items) * len(models) * len(views)
    print(f"items={len(items)}  models={len(models)}  views={views}  calls={n_calls}")
    print(f"classifier label distribution (full text): {dict(Counter(items.cls_full))}")
    print(f"classifier label distribution (previews):  {dict(Counter(items.cls_preview))}")
    print(f"items whose two classifier views disagree: "
          f"{int((items.cls_full != items.cls_preview).sum())}/{len(items)}")

    env_var = "OPENAI_API_KEY" if args.provider == "openai" else "OPENROUTER_API_KEY"
    if args.check_key:
        k = os.environ.get(env_var, "").strip().strip('"').strip("'")
        if not k:
            sys.exit(f"{env_var} is not set.")
        print("")
        print(f"key: {len(k)} chars, starts {k[:7]}..., ends ...{k[-4:]}")
        ok, _ = check_key(k, args.provider)
        sys.exit(0 if ok else 1)

    if not args.execute:
        sample = render(items.iloc[0], "full")
        prev = render(items.iloc[0], "preview")
        print("\n--- DRY RUN, no API calls made ---")
        print("system prompt (from the released rubric):")
        print("  " + prompt[:300].replace("\n", "\n  "))
        print("\nexample user message, view=full:")
        print("  " + sample[:400].replace("\n", "\n  "))
        print("\nsame item, view=preview (round-1 reproduction):")
        print("  " + prev.replace("\n", "\n  "))
        chars = sum(len(render(r, v)) for _, r in items.iterrows() for v in views) * len(models)
        print(f"\n~{chars:,} prompt characters total (~{chars//4:,} tokens) plus reasoning.")
        print("Re-run with --execute to spend. Responses cache to")
        print(f"  {CACHE}")
        return

    api_key = os.environ.get(env_var)
    if not api_key:
        sys.exit(f"{env_var} is not set. Export it and re-run.")
    api_key = api_key.strip().strip('"').strip("'")
    print("")
    print(f"key: {len(api_key)} chars, starts {api_key[:7]}..., ends ...{api_key[-4:]}")
    if args.provider == "openrouter" and not api_key.startswith("sk-or-"):
        print("  warning: OpenRouter keys normally start with 'sk-or-'. "
              "An OpenAI or Anthropic key will be rejected with 403.")
    ok, _ = check_key(api_key, args.provider)
    if not ok:
        sys.exit("Stopping: the key was rejected, so no calls were made and nothing was cached.")

    cache, dead = load_cache()
    if dead:
        print(f"note: ignoring {dead} failed calls already in the cache; they will be retried")
    cost = 0.0
    consecutive_failures = 0
    tokens = {"in": 0, "out": 0}
    for view in views:
        for model in models:
            print(f"\n=== {model} / view={view} ===")
            for i, (_, r) in enumerate(items.iterrows(), 1):
                key = (model, view, int(r.family_id), int(r.position))
                if key in cache:
                    continue
                content, c, usage = call(model, prompt, render(r, view), api_key,
                                         provider=args.provider)
                cost += c
                tokens["in"] += int(usage.get("prompt_tokens", 0) or 0)
                tokens["out"] += int(usage.get("completion_tokens", 0) or 0)
                if content is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        sys.exit("ABORT: 5 calls in a row failed. Check OPENROUTER_API_KEY "
                                 "and network before retrying; nothing was cached.")
                    continue          # do not cache a failure
                consecutive_failures = 0
                rec = dict(model=model, view=view, family_id=int(r.family_id),
                           position=int(r.position), label=parse_label(content),
                           raw=content, cost=c, provider=args.provider,
                           usage={k: usage.get(k) for k in
                                  ("prompt_tokens", "completion_tokens")})
                append_cache(rec)
                cache[key] = rec
                if i % 10 == 0:
                    if args.provider == "openai":
                        print(f"  {i}/{len(items)}  tokens {tokens['in']:,} in / "
                              f"{tokens['out']:,} out (OpenAI reports no cost)")
                    else:
                        print(f"  {i}/{len(items)}  running cost ${cost:.4f}")
                if args.provider == "openrouter" and cost > args.max_cost:
                    sys.exit(f"ABORT: cost ${cost:.2f} exceeded --max-cost {args.max_cost}")
    print(f"\nnew spend this run: ${cost:.4f}")

    # ------------------------------------------------------------ score
    human = None
    hf = [f for f in os.listdir(HUMAN_DIR) if "severity" in f]
    if hf and args.items == "round1":
        h = pd.read_csv(os.path.join(HUMAN_DIR, hf[0]))
        hmap = {(int(a), int(b)): str(c).strip().lower()
                for a, b, c in zip(h.family_id, h.position, h.your_label)}
        human = [hmap.get((int(r.family_id), int(r.position))) for _, r in items.iterrows()]

    cls_full = list(items.cls_full)
    cls_prev = list(items.cls_preview)
    labels = {}
    for view in views:
        for model in models:
            labels[(model, view)] = [
                cache.get((model, view, int(r.family_id), int(r.position)), {}).get("label")
                for _, r in items.iterrows()]

    res = {"n_items": int(len(items)), "item_set": args.items, "models": models,
           "views": views, "preview_chars": PREVIEW_CHARS,
           "classifier_views_disagree": int((items.cls_full != items.cls_preview).sum()),
           "agreement": {}, "paired_view_test": {}, "inter_judge_kappa": {},
           "confusion_vs_classifier_full": {}, "parse_failures": {}}

    def agree(pred, truth):
        pairs = [(p, t) for p, t in zip(pred, truth) if p and t]
        return dict(n=len(pairs),
                    pct=round(100 * sum(p == t for p, t in pairs) / len(pairs), 1) if pairs else None,
                    kappa=kappa([p for p, _ in pairs], [t for _, t in pairs]))

    for (model, view), preds in labels.items():
        key = f"{model}|{view}"
        res["parse_failures"][key] = int(sum(1 for p in preds if p is None))
        res["agreement"][key] = {
            "vs_classifier_full_text": agree(preds, cls_full),
            "vs_classifier_previews": agree(preds, cls_prev)}
        if human:
            res["agreement"][key]["vs_human_round1"] = agree(preds, human)
        res["confusion_vs_classifier_full"][key] = confusion(
            [p or "none" for p in preds], cls_full)

    if len(views) == 2:
        for model in models:
            a = [x or "none" for x in labels[(model, "preview")]]
            b = [x or "none" for x in labels[(model, "full")]]
            res["paired_view_test"][model] = {
                "changed_label": int(sum(x != y for x, y in zip(a, b))),
                "mcnemar_vs_classifier_full": mcnemar_exact(a, b, cls_full),
                "kappa_between_views": kappa(a, b)}

    for view in views:
        if len(models) == 2:
            res["inter_judge_kappa"][view] = kappa(
                [x or "none" for x in labels[(models[0], view)]],
                [x or "none" for x in labels[(models[1], view)]])

    res["provider"] = args.provider
    res["request_params"] = build_body(args.provider, models[0], "<system>", "<user>", 2000)
    res["request_params"].pop("messages", None)
    # OpenAI returns no cost field, so record null rather than a misleading 0.0
    res["total_cost_usd_this_run"] = (round(cost, 4) if args.provider == "openrouter"
                                      else None)
    res["tokens_this_run"] = dict(tokens)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    for k, v in res["agreement"].items():
        print(f"  {k:<40} vs full-text classifier: "
              f"{v['vs_classifier_full_text']['pct']}%  "
              f"(kappa {v['vs_classifier_full_text']['kappa']})")


main()
