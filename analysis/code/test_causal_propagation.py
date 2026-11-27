"""Recheck of exp5_causal_propagation.py and score_causal_propagation.py.
Spends nothing, makes no real calls.

Fidelity to the release (the point of a replay):
  F1  SYS_TASK_SUMMARY is the released prompt, byte for byte
  F2  the user prompt matches generate_summary's, word for word
  F3  the request matches call_gpt: Responses API, temperature 1.0,
      truncation auto, ONE image, and gpt-4.1 (call_gpt's default, which
      generate_summary relies on by passing no model)
  F4  the history is passed as a Python list, as the release passes it

Design integrity:
  M1  50 families, quotas 30 total / 20 partial, no cosmetic, distinct families
  M2  every family's two histories actually DIFFER, else there is no contrast
  M3  the recorded "released_instruction" really is task_level_6 from the release
  M4  eligibility: six rungs, >=1 rewrite in the prefix, no NONE collapse
  M5  repeats duplicate base items and differ only in the repeat index
  S1  the screenshot used is the LAST image of rung 6, which is what
      generate_and_save_traces_persona.py:171 passes for level 6

Safety and scoring:
  N1  a dry run makes no network calls
  N2  a failed call is not cached
  C1  the scorer's arithmetic, on a synthetic cache with known answers
"""
import os, sys, json, re, subprocess, tempfile, shutil, zipfile, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, RUNG_TEXT, ZIPDIR, PIPELINE
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "exp5_causal_propagation.py")
SCORE = os.path.join(HERE, "score_causal_propagation.py")
GEN = os.environ.get("AGENTSYNTH_SRC", os.path.join("AgentSynth", "agentsynth"))
ALL_TASKS = os.path.join(os.environ.get("AGENTSYNTH_DIR", "AgentSynth"), "all_tasks.jsonl")
fails = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + str(detail)) if detail else ""))
    if not ok:
        fails.append(label)


spec = importlib.util.spec_from_file_location("e5", EXP)
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
src = open(EXP, encoding="utf-8").read()
code_only = src[src.index('"""', src.index('"""') + 3) + 3:]
prompts_src = open(os.path.join(GEN, "prompts.py"), encoding="utf-8").read()
utils_src = open(os.path.join(GEN, "utils.py"), encoding="utf-8").read()

# ---------------------------------------------------------------- F1-F4
released = re.search(r'SYS_TASK_SUMMARY\s*=\s*"""(.*?)"""', prompts_src, re.S).group(1)
check("F1 SYS_TASK_SUMMARY is byte-identical to the released prompt",
      e5.sys_task_summary() == released, f"{len(released)} chars")

gs = utils_src[utils_src.index("def generate_summary(task_history, img):"):]
gs = gs[:gs.index("\ndef ")]
tmpl = re.search(r'user_prompt = f"(.*?)"\s*\n', gs).group(1)
HIST = ["do A", "do B"]
check("F2 user prompt matches generate_summary word for word",
      e5.user_prompt(HIST) == tmpl.replace("{task_history}", str(HIST)),
      f"ours={e5.user_prompt(HIST)[:70]!r}")

check("F3 posts to the Responses API",
      'pilot.post_responses' in code_only and "chat/completions" not in code_only)
for tok, why in [('"temperature": 1.0', "temperature 1.0"),
                 ('"truncation": "auto"', 'truncation "auto"'),
                 ('"type": "input_text"', "input_text parts"),
                 ('"type": "input_image"', "input_image parts")]:
    check(f"F3 request keeps {why}", tok in code_only)
check("F3 exactly one image per call, as generate_summary sends",
      "payload_imgs = [img_b64]" in code_only)
default_model = re.search(r"def call_gpt\(sys_prompt, user_prompt, img, model\s*=\s*'([^']+)'",
                          utils_src).group(1)
check("F3 model is call_gpt's default, which generate_summary inherits",
      e5.MODEL == default_model, f"ours={e5.MODEL}, call_gpt default={default_model}")
check("F4 the history is passed as a list, as the release passes it",
      e5.user_prompt(HIST).find(str(HIST)) > 0)

# ---------------------------------------------------------------- M1-M5
man = json.load(open(os.path.join(RESULTS, "causal_propagation", "manifest.json"),
                     encoding="utf-8"))
base = [m for m in man if m["repeat"] == 0]
sev = pd.Series([m["worst_severity"] for m in base]).value_counts().to_dict()
check("M1 fifty families, 30 total / 20 partial, no cosmetic",
      len(base) == 50 and sev == {"total": 30, "partial": 20}, str(sev))
check("M1 families are distinct", len({m["family_id"] for m in base}) == 50)

same = [m["family_id"] for m in base
        if m["history_rewritten"] == m["history_original"]]
check("M2 every family's two histories differ, so there is a contrast", not same,
      f"{len(same)} identical")
diff_pos = [sum(1 for a, b in zip(m["history_rewritten"], m["history_original"]) if a != b)
            for m in base]
check("M2 the number of differing rungs matches the contaminated count",
      all(d == m["n_contaminated"] for d, m in zip(diff_pos, base)),
      f"differing rungs per family: min {min(diff_pos)}, max {max(diff_pos)}")

tasks = [json.loads(l) for l in open(ALL_TASKS, encoding="utf-8")]
bad = [m["family_id"] for m in base
       if (m["released_instruction"] or "").strip()
       != (tasks[m["family_id"] - 1].get("task_level_6", "") or "").strip()]
check("M3 released_instruction is task_level_6 from the public release", not bad, str(bad[:3]))

aud = pd.read_csv(AUDIT_CSV)
info = {(int(r.family_id), int(r.position)): r for _, r in aud.iterrows()}
prob = []
for m in base:
    rung = [info[(m["family_id"], p)] for p in range(1, 7)]
    if not any(str(r.contaminated) == "True" for r in rung):
        prob.append((m["family_id"], "no rewrite in prefix"))
    if any(str(r.is_none_replacement) == "True" for r in rung):
        prob.append((m["family_id"], "NONE collapse present"))
    if len(m["history_rewritten"]) != 6 or len(m["history_original"]) != 6:
        prob.append((m["family_id"], "history shorter than 6"))
    worst = ("total" if any(r.severity == "total" for r in rung)
             else "partial" if any(r.severity == "partial" for r in rung) else "cosmetic")
    if worst != m["worst_severity"]:
        prob.append((m["family_id"], "severity label"))
check("M4 eligibility rules hold for every sampled family", not prob, str(prob[:3]))

reps = [m for m in man if m["repeat"] > 0]
keys = {m["family_id"] for m in base}
check("M5 repeats duplicate base families and differ only in the index",
      len(reps) == 20 and all(r["family_id"] in keys for r in reps)
      and all(r["history_rewritten"] ==
              next(b for b in base if b["family_id"] == r["family_id"])["history_rewritten"]
              for r in reps),
      f"{len(reps)} repeat items over {len({r['family_id'] for r in reps})} families")

# ---------------------------------------------------------------- S1
m0 = base[0]
with zipfile.ZipFile(os.path.join(ZIPDIR, m0["zip"])) as z:
    raw = json.loads(z.read(f"{m0['family_id']}.json").decode("utf-8", "replace"))
shots, meta = None, None
import importlib.util as iu
pspec = iu.spec_from_file_location("pilot", os.path.join(HERE, "verifier_replay_pilot.py"))
pilot = iu.module_from_spec(pspec); pspec.loader.exec_module(pilot)
shots, meta = pilot.screenshots_for(m0["family_id"], 6, m0["zip"])
check("S1 the screenshots come from rung 6's slot",
      shots and shots == (raw["screenshots"][5] or []),
      f"{len(shots)} images")
gen_src = open(os.path.join(GEN, "generate_and_save_traces_persona.py"),
                encoding="utf-8").read()
check("S1 the call sends the LAST image of that rung, as the pipeline does",
      "imgs[fid] = shots[-1]" in code_only
      and "data_save['screenshots'][i - 1][-1]" in gen_src,
      "exp5 uses shots[-1]; the generator uses screenshots[i-1][-1]")
check("S1 that rung's stored label matches the manifest's history",
      (meta.get("task_history_in_file") or "").strip() == m0["history_rewritten"][5].strip())

# ---------------------------------------------------------------- N1/N2
tmp = tempfile.mkdtemp(prefix="causal_")
os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
shutil.copy(RUNG_TEXT, os.path.join(tmp, "data", "rung_text.jsonl"))
os.makedirs(os.path.join(tmp, "results", "causal_propagation"), exist_ok=True)
shutil.copy(os.path.join(RESULTS, "causal_propagation", "manifest.json"),
            os.path.join(tmp, "results", "causal_propagation", "manifest.json"))
stub = os.path.join(tmp, "stub.py")
open(stub, "w").write(
    "import urllib.request, urllib.error, os, atexit\n_n={'c':0}\n"
    "def _f(req, timeout=0):\n    _n['c']+=1\n"
    "    raise urllib.error.HTTPError(req.full_url,500,'stub',None,None)\n"
    "urllib.request.urlopen=_f\n"
    "atexit.register(lambda: open(os.environ['NCALLS'],'w').write(str(_n['c'])))\n")
runner = os.path.join(tmp, "run.py")
open(runner, "w").write(
    f"import runpy, sys\nexec(open(r'{stub}').read())\n"
    f"sys.argv=['exp5_causal_propagation.py']+sys.argv[1:]\n"
    f"runpy.run_path(r'{EXP}', run_name='__main__')\n")
env = dict(os.environ, NCALLS=os.path.join(tmp, "n.txt"), PYTHONPATH=HERE,
           ANALYSIS_DIR=tmp, OPENAI_API_KEY="sk-test")
subprocess.run([sys.executable, runner], capture_output=True, text=True, env=env, cwd=tmp)
check("N1 a dry run makes no network calls", int(open(env["NCALLS"]).read()) == 0)
open(env["NCALLS"], "w").write("0")
p = subprocess.run([sys.executable, runner, "--execute", "--limit", "2"],
                   capture_output=True, text=True, env=env, cwd=tmp)
cache = os.path.join(tmp, "results", "causal_propagation", "cache.jsonl")
check("N2 failed calls are attempted but never cached",
      int(open(env["NCALLS"]).read()) > 0 and not os.path.exists(cache),
      f"{open(env['NCALLS']).read()} attempts, cache {'exists' if os.path.exists(cache) else 'absent'}")

# ---------------------------------------------------------------- C1 scorer
syn = []
for i in range(20):
    fid = base[i]["family_id"]
    rel = "alpha beta gamma delta epsilon zeta"
    # replay reproduces the released text; counterfactual is further away for 16/20
    rep = rel if i < 16 else "completely different wording entirely"
    cf = "completely different wording entirely" if i < 16 else rel
    for arm, task in [("replay", rep), ("counterfactual", cf)]:
        syn.append(dict(family_id=fid, level=6, arm=arm, repeat=0,
                        worst_severity=base[i]["worst_severity"],
                        n_contaminated=base[i]["n_contaminated"], task=task,
                        thoughts="t", parsed_ok=True, raw="{}", usage={},
                        latency_s=1.0, model="gpt-4.1", released_instruction=rel))
with open(cache, "w", encoding="utf-8") as f:
    for r in syn:
        f.write(json.dumps(r) + "\n")
p = subprocess.run([sys.executable, SCORE], capture_output=True, text=True,
                   env=env, cwd=tmp)
md_path = os.path.join(tmp, "CAUSAL_PROPAGATION.md")
ok = os.path.exists(md_path)
check("C1 the scorer runs on a synthetic cache", ok, p.stderr[-200:] if not ok else "")
if ok:
    md = open(md_path, encoding="utf-8").read()
    check("C1 it reports the planted 16/20 direction", "16/20 families" in md,
          [l for l in md.split("\n") if "families further away" in l][:1])
    # 16 of the 20 planted items have replay == released (similarity 1.0) and 4
    # are reversed (0.097), so the planted arm means are 0.819 and 0.278
    check("C1 the arm means match the planted data",
          "| replay (rewritten history) | **0.819** |" in md
          and "| counterfactual (intended history) | **0.278** |" in md,
          [l for l in md.split("\n")
           if l.startswith("| replay") or l.startswith("| counterfactual")])
    check("C1 limitations mention temperature and the NONE exclusion",
          "temperature 1.0" in md and "NONE" in md)
shutil.rmtree(tmp, ignore_errors=True)

print("\nFAILED:", fails if fails else "none")
