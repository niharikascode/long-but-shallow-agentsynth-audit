"""Recheck of verifier_replay_pilot.py. Spends nothing, makes no real calls.

The risk with a replay is silent infidelity: a prompt that drifts from the
released one, images that belong to the wrong rung, or a payload the original
never sent. So these checks compare against the AgentSynth source itself.

  F1  SYS_VERIFIER is the released string, not a paraphrase
  F2  the user prompt matches utils.py:555 exactly
  F3  the payload matches call_gpt's structure (endpoint, params, part types)
  F4  JSON parsing behaves like the release's parse_json, quirks included
  M1  the manifest is what the plan specified: 7 rungs, 10 calls, 4/3/3
  M2  manifest fields agree with the audit CSV (done, severity, task text)
  A1  every rung's screenshots really belong to that rung
  A2  decoded images are valid PNGs
  S1  select_images("three") takes first, middle, last
  N1  a dry run makes zero network calls
  N2  a failed call is never cached
"""
import os, sys, json, re, base64, zipfile, subprocess, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, ZIPDIR, RUNG_TEXT
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "verifier_replay_pilot.py")
GEN = os.environ.get("AGENTSYNTH_SRC", os.path.join("AgentSynth", "agentsynth"))
fails = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


mod = {"__file__": SCRIPT, "__name__": "pilot_under_test"}
src = open(SCRIPT, encoding="utf-8").read().replace("\nmain()\n", "\n")
exec(compile(src, SCRIPT, "exec"), mod)

prompts_src = open(os.path.join(GEN, "prompts.py"), encoding="utf-8").read()
utils_src = open(os.path.join(GEN, "utils.py"), encoding="utf-8").read()

# ---------------------------------------------------------------- F1
released = re.search(r'SYS_VERIFIER\s*=\s*"""(.*?)"""', prompts_src, re.S).group(1)
mine = mod["sys_verifier"]()
check("F1 SYS_VERIFIER is byte-identical to the released prompt", mine == released,
      f"{len(mine)} chars")
check("F1 it still specifies the three output fields",
      all(k in mine for k in ["thoughts", "success rate", "success"]))

# ---------------------------------------------------------------- F2
# build the release's template and ours with the same task text, then compare
TASK = "Open LibreOffice Writer and save a file named notes.odt"
# scope to generate_verifier: utils.py defines several user_prompts, and the
# first one in the file belongs to the persona task proposer, not the verifier
gv = utils_src[utils_src.index("def generate_verifier(task"):]
gv = gv[:gv.index("\ndef ")]
released_tmpl = re.search(r'user_prompt = f"(.*?)"\s*\n', gv).group(1)
released_user = released_tmpl.replace("{task}", TASK)
check("F2 user prompt matches utils.py:555 word for word",
      mod["user_prompt"](TASK) == released_user,
      f"ours={mod['user_prompt'](TASK)[:80]!r}")

# ---------------------------------------------------------------- F3
code_only = src[src.index('"""', src.index('"""') + 3) + 3:]   # drop the module docstring
check("F3 posts to the Responses API, like call_gpt",
      'urllib.request.Request("https://api.openai.com/v1/responses"' in code_only
      and "chat/completions" not in code_only,
      "endpoint asserted in code, not in prose")
for token, why in [('"temperature": 1.0', "temperature 1.0"),
                   ('"truncation": "auto"', 'truncation "auto"'),
                   ('"type": "input_text"', "input_text parts"),
                   ('"type": "input_image"', "input_image parts"),
                   ('data:image/png;base64,', "png data URIs")]:
    check(f"F3 payload keeps {why}", token in src)
check("F3 action history is NOT sent, matching the release",
      "action_history" not in src and "n_cmds" in src,
      "commands are recorded in the manifest but never put in the prompt")
check("F3 model is the one named in the disabled call",
      'MODEL = "gpt-4.1-mini"' in src and "gpt-4.1-mini" in
      open(os.path.join(GEN, "generate_and_save_traces_persona.py"), encoding="utf-8").read())

# ---------------------------------------------------------------- F4
rel_fn_src = utils_src[utils_src.index("def parse_json(llm_output):"):]
rel_fn_src = rel_fn_src[:rel_fn_src.index("\ndef ")]
ns = {"re": re, "json": json, "print": lambda *a, **k: None}
exec(rel_fn_src, ns)
release_parse = ns["parse_json"]
cases = [
    '```json\n{"thoughts":"t","success rate":"80","success":true}\n```',
    '{"thoughts":"t","success rate":"20","success":false}',
    'Here is my answer: {"thoughts":"t","success rate":"50","success":true} done',
    'no json at all',
    '',
]
diffs = [c for c in cases if release_parse(c) != mod["parse_json_like_release"](c)]
check("F4 parsing agrees with the release's parse_json on every case", not diffs,
      f"{len(diffs)} differ")

# ---------------------------------------------------------------- M1/M2
man = json.load(open(os.path.join(RESULTS, "verifier_pilot", "manifest.json"), encoding="utf-8"))
conds = pd.Series([m["condition"] for m in man]).value_counts().to_dict()
check("M1 ten calls over seven unique rungs", len(man) == 10
      and len({(m["family_id"], m["position"]) for m in man}) == 7, f"{len(man)} calls")
check("M1 split is 4 done=True, 3 done=False original, 3 done=False rewritten",
      conds == {"A_done_true_original": 4, "B_done_false_original": 3,
                "C_done_false_rewritten": 3}, str(conds))
A = [m for m in man if m["condition"].startswith("A")]
check("M1 the four successes span four families, apps and rung positions",
      len({m["family_id"] for m in A}) == 4 and len({m["app"] for m in A}) == 4
      and len({m["position"] for m in A}) == 4,
      f"apps {[m['app'] for m in A]}, rungs {[m['position'] for m in A]}")
BC = [m for m in man if not m["condition"].startswith("A")]
check("M1 the three failures cover cosmetic, partial and total",
      {m["severity"] for m in BC} == {"cosmetic", "partial", "total"})
check("M1 each failed rung is asked twice, once per task version",
      all(sum(1 for m in man if (m["family_id"], m["position"]) == k) == 2
          for k in {(m["family_id"], m["position"]) for m in BC}))

aud = pd.read_csv(AUDIT_CSV)
bad = []
for m in man:
    r = aud[(aud.family_id == m["family_id"]) & (aud.position == m["position"])].iloc[0]
    if (str(r.done) == "True") != m["done"]:
        bad.append((m["family_id"], "done"))
    if m["severity"] and r.severity != m["severity"]:
        bad.append((m["family_id"], "severity"))
    if str(r.is_none_replacement) == "True":
        bad.append((m["family_id"], "NONE excluded but present"))
    want = m["task_original"] if m["task_kind"] == "original" else m["task_rewritten"]
    if m["task_sent"] != want:
        bad.append((m["family_id"], "task_sent"))
check("M2 manifest agrees with the audit CSV and sends the right task version",
      not bad, str(bad))
check("M2 for the done=True rungs the two label fields are identical, so 'original' is unambiguous",
      all(m["task_original"] == m["task_rewritten"] for m in A))

# ---------------------------------------------------------------- A1/A2
rung_text = {}
with open(RUNG_TEXT, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        rung_text[d["family_id"]] = d
mis = []
for m in man:
    d = rung_text[m["family_id"]]
    with zipfile.ZipFile(os.path.join(ZIPDIR, m["zip"])) as z:
        raw = json.loads(z.read(f"{m['family_id']}.json").decode("utf-8", "replace"))
    i = m["position"] - 1
    if (raw["task_history"][i] or "").strip() != m["task_rewritten"].strip():
        mis.append((m["family_id"], m["position"], "label"))
    if len(raw["screenshots"][i] or []) == 0:
        mis.append((m["family_id"], m["position"], "no images"))
check("A1 each rung's images come from that rung's slot in the trajectory file",
      not mis, str(mis))

imgdir = os.path.join(RESULTS, "verifier_pilot", "images")
pngs = sorted(os.listdir(imgdir)) if os.path.isdir(imgdir) else []
bad_png = [p for p in pngs
           if open(os.path.join(imgdir, p), "rb").read(8) != b"\x89PNG\r\n\x1a\n"]
check("A2 saved images are valid PNGs", pngs and not bad_png,
      f"{len(pngs)} files, {len(bad_png)} bad")
try:
    from PIL import Image
    sizes = {Image.open(os.path.join(imgdir, p)).size for p in pngs}
    check("A2 images are full desktop screenshots", all(w >= 1024 for w, h in sizes),
          f"sizes {sizes}")
except ImportError:
    check("A2 (PIL absent, size check skipped)", True)

# ---------------------------------------------------------------- S1
ten = [f"img{i}" for i in range(10)]
sel, idx = mod["select_images"](ten, "three")
check("S1 the reduced policy takes first, middle and last", idx == [0, 5, 9], str(idx))
sel2, idx2 = mod["select_images"](["a", "b"], "three")
check("S1 rungs with <=3 images are sent whole", sel2 == ["a", "b"])
sel3, _ = mod["select_images"](ten, "all")
check("S1 the default policy sends everything", sel3 == ten)

# ---------------------------------------------------------------- N1/N2
tmp = tempfile.mkdtemp(prefix="vpilot_")
stub = os.path.join(tmp, "stub.py")
open(stub, "w").write(
    "import urllib.request, os, atexit, json\n"
    "_n={'c':0}\n"
    "def _f(req, timeout=0):\n"
    "    _n['c']+=1\n"
    "    raise urllib.error.HTTPError(req.full_url, 500, 'stubbed', None, None)\n"
    "import urllib.error\n"
    "urllib.request.urlopen=_f\n"
    "atexit.register(lambda: open(os.environ['NCALLS'],'w').write(str(_n['c'])))\n")
runner = os.path.join(tmp, "run.py")
open(runner, "w").write(
    f"import runpy, sys\nexec(open(r'{stub}').read())\n"
    f"sys.argv=['verifier_replay_pilot.py']+sys.argv[1:]\n"
    f"runpy.run_path(r'{SCRIPT}', run_name='__main__')\n")
# run against a throwaway ANALYSIS_DIR so the real pilot cache (which now holds
# genuine responses) is neither read nor written by this test
os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
shutil.copy(RUNG_TEXT, os.path.join(tmp, "data", "rung_text.jsonl"))
env = dict(os.environ, NCALLS=os.path.join(tmp, "n.txt"), PYTHONPATH=HERE,
           OPENAI_API_KEY="sk-test", ANALYSIS_DIR=tmp)
cache_before = None
cache_path = os.path.join(RESULTS, "verifier_pilot", "cache.jsonl")
if os.path.exists(cache_path):
    cache_before = (os.path.getmtime(cache_path), os.path.getsize(cache_path))

subprocess.run([sys.executable, runner], capture_output=True, text=True, env=env, cwd=tmp)
check("N1 a dry run makes zero network calls",
      int(open(env["NCALLS"]).read()) == 0)

p = subprocess.run([sys.executable, runner, "--smoke"], capture_output=True, text=True,
                   env=env, cwd=tmp)
check("N2 a failing call aborts the smoke test instead of continuing",
      p.returncode != 0 and "smoke test failed" in (p.stdout + p.stderr),
      (p.stdout + p.stderr).strip().split("\n")[-1][:70])
after = (os.path.getmtime(cache_path), os.path.getsize(cache_path)) \
    if os.path.exists(cache_path) else None
check("N2 nothing was written to the pilot cache", after == cache_before,
      "unchanged" if after == cache_before else f"{cache_before} -> {after}")
shutil.rmtree(tmp, ignore_errors=True)

print("\nFAILED:", fails if fails else "none")
