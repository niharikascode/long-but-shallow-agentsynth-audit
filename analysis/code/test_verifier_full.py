"""Recheck of verifier_replay_full.py and score_verifier_replay.py. Spends nothing.

Sampling checks run against the real manifest. Scoring checks run against a
SYNTHETIC cache with known answers, written into a throwaway directory, so the
arithmetic is verified rather than eyeballed.

  S1  the sample is the design: 50/50/50, 100 rungs, 100 families
  S2  A is spread over rung positions; B/C hit the severity quotas
  S3  B and C are the same rungs, so the contrast is paired
  S4  no NONE collapses, no done=True rung in B/C, no done=False rung in A
  S5  each call sends the task version its condition claims
  S6  repeats duplicate existing calls and differ only in `repeat`
  R1  the runner reuses the pilot's call path instead of redefining it
  R2  the cache key includes `repeat`, so repeats are not collapsed
  R3  a dry run makes no network calls
  C1  truthy() reads the verdict shapes the model actually returns
  C2  the Wilson interval matches statsmodels
  C3  A/B/C rates, the severity table and the paired counts are right
  C4  repeat-consistency counts agreement correctly
"""
import os, sys, json, re, subprocess, tempfile, shutil, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_CSV, RUNG_TEXT
import pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "verifier_replay_full.py")
SCORE = os.path.join(HERE, "score_verifier_replay.py")
fails = []


def check(label, ok, detail=""):
    detail = "" if detail == "" else str(detail)
    print(("PASS  " if ok else "FAIL  ") + label + (("   " + detail) if detail else ""))
    if not ok:
        fails.append(label)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


full_mod = load(FULL, "vfull")
score_mod = load(SCORE, "vscore")
man = json.load(open(os.path.join(RESULTS, "verifier_full", "manifest.json"), encoding="utf-8"))
d = pd.DataFrame(man)
base = d[d.repeat == 0]

# ---------------------------------------------------------------- S1-S6
counts = base.condition.value_counts().to_dict()
check("S1 fifty calls in each condition",
      counts == {"A_done_true_original": 50, "B_done_false_original": 50,
                 "C_done_false_rewritten": 50}, str(counts))
check("S1 one hundred rungs in one hundred distinct families",
      len(base.groupby(["family_id", "position"])) == 100
      and base.family_id.nunique() == 100,
      f"{len(base.groupby(['family_id','position']))} rungs, {base.family_id.nunique()} families")

A = base[base.condition.str.startswith("A")]
B = base[base.condition.str.startswith("B")]
C = base[base.condition.str.startswith("C")]
pos = A.position.value_counts().to_dict()
check("S2 done=True sample covers all six rung positions evenly",
      set(pos) == {1, 2, 3, 4, 5, 6} and max(pos.values()) - min(pos.values()) <= 1, str(pos))
sev = B.severity.value_counts().to_dict()
check("S2 severity quotas are met (cosmetic is scarce, 41 corpus-wide)",
      sev == {"partial": 20, "total": 20, "cosmetic": 10}, str(sev))

check("S3 B and C are the same rungs, so the contrast is paired",
      set(zip(B.family_id, B.position)) == set(zip(C.family_id, C.position)))

aud = pd.read_csv(AUDIT_CSV)
info = {(int(r.family_id), int(r.position)): r for _, r in aud.iterrows()}
bad = []
for _, r in base.iterrows():
    a = info[(int(r.family_id), int(r.position))]
    is_done = str(a.done) == "True"
    if r.condition.startswith("A") and not is_done:
        bad.append((r.family_id, "A but done=False"))
    if not r.condition.startswith("A") and is_done:
        bad.append((r.family_id, "B/C but done=True"))
    if str(a.is_none_replacement) == "True":
        bad.append((r.family_id, "NONE collapse"))
    if not r.condition.startswith("A") and a.severity != r.severity:
        bad.append((r.family_id, "severity"))
check("S4 done flags, severities and NONE exclusion all agree with the audit CSV",
      not bad, str(bad[:4]))

mis = [(r.family_id, r.position) for _, r in base.iterrows()
       if r.task_sent != (r.task_original if r.task_kind == "original" else r.task_rewritten)]
check("S5 每 call sends the task version its condition names".replace("每", "each"),
      not mis, str(mis[:3]))
check("S5 for done=True rungs the two label fields coincide",
      all(r.task_original == r.task_rewritten for _, r in A.iterrows()))

reps = d[d.repeat > 0]
keys = {(r.condition, r.family_id, r.position, r.task_kind) for _, r in base.iterrows()}
check("S6 every repeat duplicates a call that exists in the base sample",
      all((r.condition, r.family_id, r.position, r.task_kind) in keys
          for _, r in reps.iterrows()) and len(reps) == 40,
      f"{len(reps)} repeat calls over {reps.groupby(['family_id','position','task_kind']).ngroups} rungs")
same = True
for (c, f, p, t), g in reps.groupby(["condition", "family_id", "position", "task_kind"]):
    b = base[(base.condition == c) & (base.family_id == f) & (base.position == p)
             & (base.task_kind == t)].iloc[0]
    if any(g.task_sent != b.task_sent):
        same = False
check("S6 repeats differ only in the repeat index, never in what is sent", same)

# ---------------------------------------------------------------- R1-R3
src = open(FULL, encoding="utf-8").read()
check("R1 the runner imports the pilot's call path rather than redefining it",
      "pilot.call_verifier" in src and "def call_verifier" not in src
      and "api.openai.com" not in src)
check("R2 the cache key includes the repeat index",
      'r.get("repeat", 0))] = r' in src and 'm["repeat"]) not in done' in src)

tmp = tempfile.mkdtemp(prefix="vfull_")
os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
shutil.copy(RUNG_TEXT, os.path.join(tmp, "data", "rung_text.jsonl"))
stub = os.path.join(tmp, "stub.py")
open(stub, "w").write(
    "import urllib.request, urllib.error, os, atexit\n"
    "_n={'c':0}\n"
    "def _f(req, timeout=0):\n"
    "    _n['c']+=1\n"
    "    raise urllib.error.HTTPError(req.full_url,500,'stub',None,None)\n"
    "urllib.request.urlopen=_f\n"
    "atexit.register(lambda: open(os.environ['NCALLS'],'w').write(str(_n['c'])))\n")
runner = os.path.join(tmp, "run.py")
open(runner, "w").write(
    f"import runpy, sys\nexec(open(r'{stub}').read())\n"
    f"sys.argv=['verifier_replay_full.py']+sys.argv[1:]\n"
    f"runpy.run_path(r'{FULL}', run_name='__main__')\n")
env = dict(os.environ, NCALLS=os.path.join(tmp, "n.txt"), PYTHONPATH=HERE,
           ANALYSIS_DIR=tmp, OPENAI_API_KEY="sk-test")
subprocess.run([sys.executable, runner], capture_output=True, text=True, env=env, cwd=tmp)
check("R3 a dry run makes no network calls", int(open(env["NCALLS"]).read()) == 0)

# ---------------------------------------------------------------- C1-C4
check("C1 truthy reads booleans and the strings models emit",
      [score_mod.truthy(v) for v in [True, False, "true", "True", "false", "False", "yes", 1]]
      == [True, False, True, True, False, False, True, True])

from statsmodels.stats.proportion import proportion_confint
for k, n in [(1, 4), (13, 50), (0, 20), (50, 50)]:
    mine = score_mod.wilson(k, n)
    ref = proportion_confint(k, n, method="wilson")
    if abs(mine[0] - ref[0]) > 1e-9 or abs(mine[1] - ref[1]) > 1e-9:
        check(f"C2 Wilson interval matches statsmodels for {k}/{n}", False,
              f"{mine} vs {tuple(ref)}")
        break
else:
    check("C2 Wilson interval matches statsmodels on every case", True)

# synthetic cache with known answers
syn = []
for i in range(50):                                   # A: 13 rejected
    syn.append(dict(condition="A_done_true_original", family_id=1000 + i, position=(i % 6) + 1,
                    task_kind="original", repeat=0, severity=None, app="x",
                    success=(i >= 13), success_rate=90, parsed_ok=True, thoughts="t",
                    usage={}, raw="{}"))
sevs = ["cosmetic"] * 10 + ["partial"] * 20 + ["total"] * 20
for i in range(50):                                   # B: all fail
    syn.append(dict(condition="B_done_false_original", family_id=2000 + i, position=3,
                    task_kind="original", repeat=0, severity=sevs[i], app="x",
                    success=False, success_rate=10, parsed_ok=True, thoughts="t",
                    usage={}, raw="{}"))
for i in range(50):                                   # C: cosmetic 2/10, partial 15/20, total 18/20
    passes = (i < 2) or (10 <= i < 25) or (30 <= i < 48)
    syn.append(dict(condition="C_done_false_rewritten", family_id=2000 + i, position=3,
                    task_kind="rewritten", repeat=0, severity=sevs[i], app="x",
                    success=passes, success_rate=95, parsed_ok=True, thoughts="t",
                    usage={}, raw="{}"))
for r in range(1, 3):                                 # repeats: 4 rungs, one unstable
    for i in range(4):
        syn.append(dict(condition="A_done_true_original", family_id=1000 + i, position=(i % 6) + 1,
                        task_kind="original", repeat=r, severity=None, app="x",
                        success=(i >= 13) if i != 2 else bool(r % 2), success_rate=50,
                        parsed_ok=True, thoughts="t", usage={}, raw="{}"))
os.makedirs(os.path.join(tmp, "results", "verifier_full"), exist_ok=True)
with open(os.path.join(tmp, "results", "verifier_full", "cache.jsonl"), "w",
          encoding="utf-8") as f:
    for r in syn:
        f.write(json.dumps(r) + "\n")

p = subprocess.run([sys.executable, SCORE], capture_output=True, text=True,
                   env=dict(env, ANALYSIS_DIR=tmp), cwd=tmp)
md = open(os.path.join(tmp, "VERIFIER_REPLAY.md"), encoding="utf-8").read()
check("C3 A rejection rate is reported from the data", "**13 of 50 (26%)" in md,
      md[md.index("## A."):][:120].replace("\n", " ") if "## A." in md else p.stderr[-200:])
check("C3 B failure rate is reported", "**50 of 50 (100%) fail**" in md)
check("C3 C pass rate is reported", "**35 of 50 (70%) PASS**" in md)
check("C3 severity table rows are right",
      "| cosmetic | 10 | 2 (20%) | 0 (0%) |" in md
      and "| partial | 20 | 15 (75%) | 0 (0%) |" in md
      and "| total | 20 | 18 (90%) | 0 (0%) |" in md,
      [l for l in md.split("\n") if l.startswith("| cosmetic")][:1])
check("C3 paired counts use the same rungs", "**35** flip from fail to pass" in md
      and "**0** flip the other way" in md,
      [l for l in md.split("\n") if "flip" in l][:1])
check("C4 repeat consistency counts the unstable rung",
      "**3/4 (75%) gave the same verdict every time.**" in md,
      [l for l in md.split("\n") if "same verdict" in l][:1])
check("C4 limitations name temperature 1.0 and the NONE exclusion",
      "temperature 1.0" in md.lower() and "NONE" in md)

shutil.rmtree(tmp, ignore_errors=True)
print("\nFAILED:", fails if fails else "none")
