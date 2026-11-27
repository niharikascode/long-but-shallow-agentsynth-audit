"""Readiness test for rerun_severity_judges.py. Spends nothing.

Runs the real script end to end with the network stubbed out, in a throwaway
directory, then checks the things that would silently ruin the rerun:

  1  the preview view reproduces round 1's user message byte for byte
  2  the item set is exactly round 1's 39 items
  3  the prompt leaks no classifier label or similarity score
  4  label parsing accepts what models actually emit and rejects junk
  5  a stubbed --execute run completes and writes both outputs
  6  agreement, kappa and the paired view test are arithmetically right
  7  re-running resumes from cache and makes zero new calls
  8  the cost cap aborts
"""
import os, sys, json, shutil, tempfile, subprocess, csv, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import PKG, RESULTS, DATA, RUNG_TEXT
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "rerun_severity_judges.py")
fails = []

# fingerprint the real cache up front: a genuine run may already have produced
# one, and this test must leave it exactly as it found it
_rc = os.path.join(RESULTS, "severity_judges_cache.jsonl")
REAL_CACHE_BEFORE = (os.path.getmtime(_rc), os.path.getsize(_rc)) if os.path.exists(_rc) else None


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


# ---------------------------------------------------------------- 1-3 static
mod = {"__file__": SCRIPT}
src = open(SCRIPT, encoding="utf-8").read().replace("\nmain()\n", "\n")
exec(compile(src, SCRIPT, "exec"), mod)

items = mod["load_items"]("round1")
round1 = pd.read_csv(os.path.join(PKG, "data", "blinded_sample_contamination_severity.csv"))

check("2 item set is exactly the round-1 sample",
      set(zip(items.family_id, items.position)) == set(zip(round1.family_id, round1.position))
      and len(items) == len(round1) == 39, f"{len(items)} items")

r1map = {(int(a), int(b)): (str(o), str(n)) for a, b, o, n in
         zip(round1.family_id, round1.position,
             round1.task_history_original_preview, round1.task_history_preview)}
bad = []
for _, r in items.iterrows():
    o, n = r1map[(int(r.family_id), int(r.position))]
    if mod["render"](r, "preview") != f"Original: {o}\n\nRewritten: {n}":
        bad.append((int(r.family_id), int(r.position)))
check("1 preview view reproduces round 1's prompt byte for byte", not bad,
      f"{len(bad)} mismatches")

full_msgs = [mod["render"](r, "full") for _, r in items.iterrows()]
check("1b full view really is longer than the preview view",
      all(len(f) >= len(mod["render"](r, "preview"))
          for f, (_, r) in zip(full_msgs, items.iterrows()))
      and sum(len(f) for f in full_msgs) > 1.4 * sum(
          len(mod["render"](r, "preview")) for _, r in items.iterrows()),
      f"{sum(len(f) for f in full_msgs):,} vs "
      f"{sum(len(mod['render'](r, 'preview')) for _, r in items.iterrows()):,} chars")

leak = [m for m in full_msgs
        if re.search(r"combined_sim|severity=|auto_label|cosmetic|partial|total", m, re.I)]
check("3 no user message leaks the classifier's label or score", not leak,
      f"{len(leak)} messages contain a label-like token")

# ---------------------------------------------------------------- 4 parsing
cases = [
    ('{"label": "total", "reasoning": "x"}', "total"),
    ('```json\n{"label":"Partial","reasoning":"y"}\n```', "partial"),
    ('Sure! {"label": "COSMETIC", "reasoning": "z"} hope that helps', "cosmetic"),
    ('{"label": "severe"}', None),
    ("no json here", None),
    (None, None),
    ('{"label": null}', None),
]
bad = [(c, mod["parse_label"](c), e) for c, e in cases if mod["parse_label"](c) != e]
check("4 label parsing handles fences, prose, case and junk", not bad, str(bad))

# ---------------------------------------------------------------- 5-8 stubbed run
tmp = tempfile.mkdtemp(prefix="judgetest_")
os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
shutil.copy(RUNG_TEXT, os.path.join(tmp, "data", "rung_text.jsonl"))

STUB = r'''
import json, sys, io, itertools, os
import urllib.request
_seq = itertools.cycle(["total", "partial", "cosmetic"])
_calls = {"n": 0}
class _R:
    def __init__(self, payload): self._p = payload
    def read(self): return self._p
    def __enter__(self): return self
    def __exit__(self, *a): return False
def _fake(req, timeout=0):
    if req.data is None:                 # GET preflight, not a judged item
        if "openai.com" in req.full_url:
            return _R(json.dumps({"data": [{"id": "gpt-5-mini"}]}).encode())
        return _R(json.dumps({"data": {"label": "stub", "usage": 0, "limit": None,
                                       "limit_remaining": 10, "is_free_tier": False}}).encode())
    _calls["n"] += 1
    body = json.loads(req.data.decode())
    if os.environ.get("STUB_BAD") == "1" and _calls["n"] % 7 == 0:
        content = "I cannot answer that."
    else:
        content = json.dumps({"label": next(_seq), "reasoning": "stub"})
    payload = json.dumps({"choices": [{"message": {"content": content}}],
                          "usage": {"cost": float(os.environ.get("STUB_COST", "0.001"))}})
    return _R(payload.encode())
urllib.request.urlopen = _fake
import atexit
atexit.register(lambda: open(os.environ["STUB_COUNT"], "w").write(str(_calls["n"])))
'''
stub_path = os.path.join(tmp, "stub.py")
open(stub_path, "w").write(STUB)

env = dict(os.environ)
env["ANALYSIS_DIR"] = tmp
env["OPENROUTER_API_KEY"] = "test-key-not-real"
env["STUB_COUNT"] = os.path.join(tmp, "ncalls.txt")
env["PYTHONPATH"] = HERE

runner = os.path.join(tmp, "run.py")
open(runner, "w").write(
    f"import runpy, sys\n"
    f"exec(open(r'{stub_path}').read())\n"
    f"sys.argv = ['rerun_severity_judges.py'] + sys.argv[1:]\n"
    f"runpy.run_path(r'{SCRIPT}', run_name='__main__')\n")


def run(args, extra_env=None):
    e = dict(env)
    e.update(extra_env or {})
    return subprocess.run([sys.executable, runner] + args, capture_output=True,
                          text=True, env=e, cwd=tmp)


p1 = run(["--execute", "--max-cost", "5"])
ncalls_1 = int(open(env["STUB_COUNT"]).read())
out_json = os.path.join(tmp, "results", "severity_judges_v2.json")
cache = os.path.join(tmp, "results", "severity_judges_cache.jsonl")
check("5 stubbed --execute run completed", p1.returncode == 0,
      p1.stderr[-300:])
check("5 both outputs written", os.path.exists(out_json) and os.path.exists(cache))
check("5 made exactly items x models x views calls", ncalls_1 == 39 * 2 * 2,
      f"{ncalls_1} calls")
check("5 cache holds one row per call",
      sum(1 for _ in open(cache, encoding="utf-8")) == 156)

res = json.load(open(out_json))
rows = [json.loads(l) for l in open(cache, encoding="utf-8")]
by = {(r["model"], r["view"], r["family_id"], r["position"]): r["label"] for r in rows}

# 6 recompute the reported agreement by hand from the cache
m0 = res["models"][0]
preds = [by[(m0, "full", int(f), int(p))] for f, p in zip(items.family_id, items.position)]
truth = list(items.cls_full)
pairs = [(a, b) for a, b in zip(preds, truth) if a and b]
hand = round(100 * sum(a == b for a, b in pairs) / len(pairs), 1)
check("6 agreement percentage recomputes from the cache",
      res["agreement"][f"{m0}|full"]["vs_classifier_full_text"]["pct"] == hand,
      f"reported {res['agreement'][f'{m0}|full']['vs_classifier_full_text']['pct']} vs {hand}")

k_mine = mod["kappa"]([a for a, _ in pairs], [b for _, b in pairs])
try:
    from sklearn.metrics import cohen_kappa_score
    k_ref = float(cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs]))
    check("6 Cohen's kappa matches scikit-learn", abs(k_mine - k_ref) < 1e-9,
          f"{k_mine:.6f} vs {k_ref:.6f}")
except ImportError:
    check("6 kappa is finite and in range", -1 <= k_mine <= 1, "(sklearn absent)")

pv = res["paired_view_test"][m0]
a = [by[(m0, "preview", int(f), int(p))] or "none" for f, p in zip(items.family_id, items.position)]
b = [by[(m0, "full", int(f), int(p))] or "none" for f, p in zip(items.family_id, items.position)]
check("6 paired view test counts label changes correctly",
      pv["changed_label"] == sum(x != y for x, y in zip(a, b)),
      f"{pv['changed_label']}")
n01 = sum(1 for x, y, t in zip(a, b, truth) if x != t and y == t)
check("6 McNemar cell counts are right",
      pv["mcnemar_vs_classifier_full"]["view_b_better"] == n01, f"{n01}")
conf = res["confusion_vs_classifier_full"][f"{m0}|full"]
check("6 confusion matrix totals equal the item count",
      sum(sum(r.values()) for r in conf.values()) == len(items))

# 7 resume
open(env["STUB_COUNT"], "w").write("0")
p2 = run(["--execute", "--max-cost", "5"])
ncalls_2 = int(open(env["STUB_COUNT"]).read())
check("7 re-running resumes from cache with zero new calls",
      p2.returncode == 0 and ncalls_2 == 0, f"{ncalls_2} new calls")

# 8 cost cap
shutil.rmtree(os.path.join(tmp, "results"))
open(env["STUB_COUNT"], "w").write("0")
p3 = run(["--execute", "--max-cost", "0.02"], {"STUB_COST": "0.01"})
check("8 cost cap aborts the run", p3.returncode != 0 and "ABORT" in (p3.stdout + p3.stderr),
      (p3.stdout + p3.stderr).strip().split("\n")[-1][:80])

# parse failures counted, not silently dropped
shutil.rmtree(os.path.join(tmp, "results"), ignore_errors=True)
open(env["STUB_COUNT"], "w").write("0")
p4 = run(["--execute", "--max-cost", "5"], {"STUB_BAD": "1"})
res4 = json.load(open(out_json))
check("4b unparseable replies are counted as parse failures, not coerced",
      sum(res4["parse_failures"].values()) > 0,
      f"{sum(res4['parse_failures'].values())} of 156 stub replies were junk by design")

# provider=openai path: single judge, OpenAI-shaped request body
shutil.rmtree(os.path.join(tmp, "results"), ignore_errors=True)
open(env["STUB_COUNT"], "w").write("0")
p_oa = run(["--execute", "--provider", "openai", "--max-cost", "5"],
           {"OPENAI_API_KEY": "sk-test", "OPENROUTER_API_KEY": ""})
n_oa = int(open(env["STUB_COUNT"]).read())
check("10 provider=openai runs one judge x two views", p_oa.returncode == 0 and n_oa == 39 * 2,
      f"{n_oa} calls")
res_oa = json.load(open(out_json))
check("10 openai request body uses max_completion_tokens, not temperature/max_tokens",
      "max_completion_tokens" in res_oa["request_params"]
      and "temperature" not in res_oa["request_params"]
      and "max_tokens" not in res_oa["request_params"], str(res_oa["request_params"]))
check("10 results record the provider and token counts",
      res_oa.get("provider") == "openai" and "tokens_this_run" in res_oa)
rows_oa = [json.loads(l) for l in open(cache, encoding="utf-8")]
check("10 cache rows are tagged with the provider that produced them",
      all(r.get("provider") == "openai" for r in rows_oa))

# no key -> refuses
p5 = run(["--execute"], {"OPENROUTER_API_KEY": "", "OPENAI_API_KEY": ""})
check("8b missing API key exits with a clear message",
      p5.returncode != 0 and "OPENROUTER_API_KEY" in (p5.stdout + p5.stderr))

# dry run makes no calls and needs no key
open(env["STUB_COUNT"], "w").write("0")
p6 = run([], {"OPENROUTER_API_KEY": ""})
check("8c dry run needs no key and makes no calls",
      p6.returncode == 0 and int(open(env["STUB_COUNT"]).read()) == 0)

real_cache = os.path.join(RESULTS, "severity_judges_cache.jsonl")
after = (os.path.getmtime(real_cache), os.path.getsize(real_cache))     if os.path.exists(real_cache) else None
check("9 the real results directory was not written to by this test",
      after == REAL_CACHE_BEFORE,
      "unchanged" if after == REAL_CACHE_BEFORE else f"{REAL_CACHE_BEFORE} -> {after}")

shutil.rmtree(tmp, ignore_errors=True)
print("\nFAILED:", fails if fails else "none")
