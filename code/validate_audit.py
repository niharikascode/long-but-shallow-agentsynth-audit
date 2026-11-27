"""
Validates the AgentSynth-audit classifiers (verifiability tier, ladder-escalation
genuineness, contamination severity) against independent LLM judgment via
OpenRouter. See audit_validation_rubric.json for the full protocol.

Usage: OPENROUTER_API_KEY=... python validate_audit.py
Outputs: validation_results.json (scored), blinded_sample_<target>.csv (human handoff)
"""
import json, csv, re, os, random, time, urllib.request, urllib.error
from collections import Counter

random.seed(20260804)

AGENTSYNTH_DIR = os.environ.get("AGENTSYNTH_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth"))
AUDIT_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "audit_per_rung.csv")
RUBRIC_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "audit_validation_rubric.json")

MODELS = ["openai/gpt-5-mini", "google/gemini-2.5-flash"]
N_PER_TARGET = 40

JUNK = [r'captcha', r'human verification', r'error message indicating', r'verification page']
WEB  = [r'subscribe', r'sign up', r'sign-up', r'newsletter',
        r'create (a new )?(google |gmail )?account', r'log ?in', r'sign in',
        r'forum post', r'post (this|the|a) (title|comment|summary)', r'create a poll',
        r'add .{0,30}to (the |your )?(shopping )?cart', r'checkout', r'purchase',
        r'contact (us )?form', r'submit .{0,30}(inquiry|request|form)',
        r'fill .{0,40}(subscription|sign-?up|registration)', r'registration (form|process)',
        r'book (a|the)', r'reserve']
ART  = [r'\.(xlsx|ods|odt|docx|txt|pdf|csv|md|py|cpp|jpg|png|gif|m3u|html|xcf)\b',
        r'save (it|the|this|a|as)', r'libreoffice (calc|writer|impress)', r'spreadsheet',
        r'gimp', r'visual studio code|vs code', r'text editor|nano',
        r'(create|make) (a )?(new )?(folder|directory|file|document|presentation|image)',
        r'rename', r'move (it|the|this|.{0,20}file)', r'export', r'download', r'playlist',
        r'thunderbird', r'ubuntu calendar|calendar application', r'enter .{0,30}(cell|column|row)']

def classify_verifiability(t):
    tl = t.lower()
    if any(re.search(p, tl) for p in JUNK): return "JUNK"
    art = any(re.search(p, tl) for p in ART)
    web = any(re.search(p, tl) for p in WEB)
    if art and web: return "MIXED"
    if art: return "ARTIFACT"
    if web: return "WEB-STATE"
    return "READ-ONLY"

def jaccard(a, b):
    A, B = set(a.lower().split()), set(b.lower().split())
    return len(A & B) / max(1, len(A | B))

def is_scorable(s):
    return bool(s.strip()) and s.strip().upper() != "NONE" and all(ord(c) < 128 for c in s) and len(s.split()) >= 3

def classify_ladder(l1, l6):
    if not is_scorable(l1):
        return "UNSCORABLE"
    j = jaccard(l1, l6)
    if j < 0.30: return "genuine"
    if j < 0.55: return "partial"
    return "collapsed"

def call_openrouter(model, system_prompt, user_content, api_key, max_tokens=600):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_content}],
        "max_tokens": max_tokens,
        "reasoning": {"effort": "low"},
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.loads(resp.read())
                content = d["choices"][0]["message"]["content"]
                cost = d.get("usage", {}).get("cost", 0)
                return content, cost
        except Exception as e:
            print(f"  retry {attempt} ({model}): {e}")
            time.sleep(3)
    return None, 0

def parse_label(content):
    if not content:
        return None
    m = re.search(r'\{.*\}', content, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0)).get("label")
    except Exception:
        return None

def multiclass_kappa(labels_a, labels_b):
    n = len(labels_a)
    if n == 0:
        return None
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pa = Counter(labels_a); pb = Counter(labels_b)
    pe = sum((pa[c] / n) * (pb[c] / n) for c in cats)
    if pe >= 0.999:
        return None
    return (po - pe) / (1 - pe)

def build_samples():
    rows = list(csv.DictReader(open(AUDIT_CSV)))
    tasks = [json.loads(l) for l in open(f"{AGENTSYNTH_DIR}/all_tasks.jsonl")]

    # --- verifiability tier: sample from task_level_6, stratified by auto label ---
    verif_items = []
    for i, t in enumerate(tasks):
        l6 = t.get("task_level_6", "")
        if not l6.strip() or l6.strip().upper() == "NONE":
            continue
        verif_items.append({"family_id": i + 1, "text": l6, "auto_label": classify_verifiability(l6)})
    by_cat = {}
    for it in verif_items:
        by_cat.setdefault(it["auto_label"], []).append(it)
    verif_sample = []
    per_cat = max(1, N_PER_TARGET // max(1, len(by_cat)))
    for cat, items in by_cat.items():
        random.shuffle(items)
        verif_sample.extend(items[:per_cat])
    random.shuffle(verif_sample)
    verif_sample = verif_sample[:N_PER_TARGET]

    # --- ladder escalation: stratified by auto label over non-degenerate families ---
    ladder_items = []
    for i, t in enumerate(tasks):
        l1, l6 = t.get("task_level_1", ""), t.get("task_level_6", "")
        lab = classify_ladder(l1, l6)
        ladder_items.append({"family_id": i + 1, "l1": l1, "l6": l6, "auto_label": lab})
    scorable = [x for x in ladder_items if x["auto_label"] != "UNSCORABLE"]
    unscorable_count = len(ladder_items) - len(scorable)
    by_cat = {}
    for it in scorable:
        by_cat.setdefault(it["auto_label"], []).append(it)
    ladder_sample = []
    per_cat = max(1, N_PER_TARGET // max(1, len(by_cat)))
    for cat, items in by_cat.items():
        random.shuffle(items)
        ladder_sample.extend(items[:per_cat])
    random.shuffle(ladder_sample)
    ladder_sample = ladder_sample[:N_PER_TARGET]

    # --- contamination severity: sample from audit_per_rung.csv where contaminated ---
    sev_items = [r for r in rows if r["contaminated"] == "True" and r["severity"]]
    by_cat = {}
    for r in sev_items:
        by_cat.setdefault(r["severity"], []).append(r)
    sev_sample = []
    per_cat = max(1, N_PER_TARGET // max(1, len(by_cat)))
    for cat, items in by_cat.items():
        random.shuffle(items)
        sev_sample.extend(items[:per_cat])
    random.shuffle(sev_sample)
    sev_sample = sev_sample[:N_PER_TARGET]

    return verif_sample, ladder_sample, sev_sample, unscorable_count, len(ladder_items)

def main():
    api_key = os.environ["OPENROUTER_API_KEY"]
    rubric = json.load(open(RUBRIC_PATH))
    verif_sample, ladder_sample, sev_sample, unscorable_count, total_families = build_samples()

    print(f"verifiability sample: {len(verif_sample)}  ladder sample: {len(ladder_sample)}  "
          f"severity sample: {len(sev_sample)}")
    print(f"ladder UNSCORABLE families excluded: {unscorable_count}/{total_families}")

    total_cost = 0.0
    results = {}

    def run_target(name, items, prompt, text_fn, auto_label_key="auto_label"):
        nonlocal total_cost
        print(f"\n=== {name}: querying {len(items)} items x {len(MODELS)} models ===")
        model_labels = {m: [] for m in MODELS}
        auto_labels = []
        for idx, it in enumerate(items):
            auto_labels.append(it[auto_label_key])
            for m in MODELS:
                content, cost = call_openrouter(m, prompt, text_fn(it), api_key)
                total_cost += cost
                label = parse_label(content)
                model_labels[m].append(label)
            if (idx + 1) % 10 == 0:
                print(f"  {idx+1}/{len(items)} done, running cost=${total_cost:.4f}")
        # agreement % per model vs automated
        agreement = {}
        for m in MODELS:
            matched = sum(1 for a, b in zip(auto_labels, model_labels[m])
                          if a is not None and b is not None and a.strip().lower() == b.strip().lower())
            valid = sum(1 for b in model_labels[m] if b is not None)
            agreement[m] = {"agree_with_auto": matched, "valid_responses": valid, "n": len(items),
                             "agreement_pct": round(100 * matched / valid, 1) if valid else None}
        kappa = None
        if len(MODELS) == 2:
            a_labels = [x or "PARSE_FAIL" for x in model_labels[MODELS[0]]]
            b_labels = [x or "PARSE_FAIL" for x in model_labels[MODELS[1]]]
            kappa = multiclass_kappa(a_labels, b_labels)
        results[name] = {
            "n": len(items), "auto_label_distribution": dict(Counter(auto_labels)),
            "agreement_vs_automated": agreement,
            "inter_llm_kappa": kappa,
            "model_labels": {m: model_labels[m] for m in MODELS},
            "auto_labels": auto_labels,
        }

    verif_rubric = rubric["targets"]["verifiability_tier"]["annotator_prompt"]
    run_target("verifiability_tier", verif_sample, verif_rubric,
                lambda it: f"Task instruction: {it['text']}")

    ladder_rubric = rubric["targets"]["ladder_escalation_genuineness"]["annotator_prompt"]
    run_target("ladder_escalation_genuineness", ladder_sample, ladder_rubric,
                lambda it: f"Rung-1: {it['l1']}\n\nRung-6: {it['l6']}")

    sev_rubric = rubric["targets"]["contamination_severity"]["annotator_prompt"]
    run_target("contamination_severity", sev_sample, sev_rubric,
                lambda it: f"Original: {it['task_history_original_preview']}\n\nRewritten: {it['task_history_preview']}",
                auto_label_key="severity")

    results["_meta"] = {"total_api_cost_usd": round(total_cost, 4), "models": MODELS,
                         "ladder_unscorable_families": unscorable_count,
                         "ladder_total_families": total_families}

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "validation_results.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\n=== DONE. total cost=${total_cost:.4f}. Results: {out_path} ===")

    # blinded CSVs for human handoff
    for name, items, cols in [
        ("verifiability_tier", verif_sample, ["family_id", "text"]),
        ("ladder_escalation_genuineness", ladder_sample, ["family_id", "l1", "l6"]),
        ("contamination_severity", sev_sample, ["family_id", "position", "task_history_original_preview", "task_history_preview"]),
    ]:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", f"blinded_sample_{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols + ["your_label", "your_confidence_1to5", "your_note"])
            w.writeheader()
            for it in items:
                row = {c: it.get(c, "") for c in cols}
                row.update({"your_label": "", "your_confidence_1to5": "", "your_note": ""})
                w.writerow(row)
        print(f"blinded sample written: {path}")

if __name__ == "__main__":
    main()
