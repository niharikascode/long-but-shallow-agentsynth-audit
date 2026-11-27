"""Confirmatory re-run of verifiability_tier validation with a stronger OpenAI model
(gpt-5.1), reusing the exact same sample and rubric as validate_audit.py, to check
whether the low agreement found with gpt-5-mini/gemini-2.5-flash persists with a
more capable judge or was a weak-model artifact."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from validate_audit import build_samples, call_openrouter, parse_label, multiclass_kappa
from collections import Counter

RUBRIC_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "audit_validation_rubric.json")

def main():
    api_key = os.environ["OPENROUTER_API_KEY"]
    rubric = json.load(open(RUBRIC_PATH))
    verif_sample, _, _, _, _ = build_samples()
    prompt = rubric["targets"]["verifiability_tier"]["annotator_prompt"]

    prior = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "validation_results.json")))
    auto_labels = prior["verifiability_tier"]["auto_labels"]
    m1_labels = prior["verifiability_tier"]["model_labels"]["openai/gpt-5-mini"]
    m2_labels = prior["verifiability_tier"]["model_labels"]["google/gemini-2.5-flash"]

    strong_labels = []
    total_cost = 0.0
    for idx, it in enumerate(verif_sample):
        content, cost = call_openrouter("openai/gpt-5.1", prompt, f"Task instruction: {it['text']}", api_key, max_tokens=800)
        total_cost += cost
        strong_labels.append(parse_label(content))
        if (idx + 1) % 10 == 0:
            print(f"  {idx+1}/{len(verif_sample)} done, cost=${total_cost:.4f}")

    def agree(a, b):
        m = sum(1 for x, y in zip(a, b) if x and y and x.strip().lower() == y.strip().lower())
        v = sum(1 for y in b if y)
        return m, v, round(100 * m / v, 1) if v else None

    print("\n=== gpt-5.1 vs automated classifier ===")
    m, v, pct = agree(auto_labels, strong_labels)
    print(f"agree={m}/{v} ({pct}%)")
    print("gpt-5.1 label distribution:", Counter(strong_labels))

    print("\n=== gpt-5.1 vs gpt-5-mini (do stronger models converge with each other?) ===")
    m, v, pct = agree(m1_labels, strong_labels)
    print(f"agree={m}/{v} ({pct}%)")
    k = multiclass_kappa([x or "PARSE_FAIL" for x in m1_labels], [x or "PARSE_FAIL" for x in strong_labels])
    print(f"kappa={k}")

    print("\n=== gpt-5.1 vs gemini-2.5-flash ===")
    m, v, pct = agree(m2_labels, strong_labels)
    print(f"agree={m}/{v} ({pct}%)")
    k = multiclass_kappa([x or "PARSE_FAIL" for x in m2_labels], [x or "PARSE_FAIL" for x in strong_labels])
    print(f"kappa={k}")

    print(f"\ntotal cost=${total_cost:.4f}")

    out = {"model": "openai/gpt-5.1", "labels": strong_labels, "auto_labels": auto_labels,
           "cost_usd": round(total_cost, 4)}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "validation_strong_judge.json"), "w"), indent=2)

if __name__ == "__main__":
    main()
