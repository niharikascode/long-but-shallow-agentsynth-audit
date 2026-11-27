"""
Scores a filled-in blinded_sample_<target>.csv against the automated label and
both LLM judges already recorded in validation_results.json. Matches rows by
family_id (+ position for contamination_severity), not by row order, so partial
or out-of-order submissions still score correctly.

Usage: python score_human_labels.py <filled_csv_path> <target_name>
  target_name in {verifiability_tier, ladder_escalation_genuineness, contamination_severity}
"""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from validate_audit import multiclass_kappa, build_samples

RESULTS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "validation_results.json")

def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    filled_csv, target = sys.argv[1], sys.argv[2]

    results = json.load(open(RESULTS_PATH))
    r = results[target]
    auto_labels = r["auto_labels"]
    llm_labels = r["model_labels"]  # {model_name: [labels...]}

    # rebuild the exact same sample (same seed) to recover family_id/position ordering
    verif_sample, ladder_sample, sev_sample, _, _ = build_samples()
    sample = {"verifiability_tier": verif_sample,
              "ladder_escalation_genuineness": ladder_sample,
              "contamination_severity": sev_sample}[target]

    def key(it):
        # normalize family_id to int on both sides (contamination_severity's sample
        # comes from a raw CSV DictReader row, so family_id is a string there, unlike
        # the other two targets where it's built as an int -- this mismatch silently
        # broke matching until fixed here)
        return (int(it["family_id"]), it.get("position", "")) if target == "contamination_severity" else it["family_id"]

    order = [key(it) for it in sample]

    human = {}
    for row in csv.DictReader(open(filled_csv)):
        k = (int(row["family_id"]), row.get("position", "")) if target == "contamination_severity" else int(row["family_id"])
        lbl = row.get("your_label", "").strip()
        if lbl:
            human[k] = lbl

    n_filled = len(human)
    print(f"target={target}  filled rows={n_filled}/{len(order)}")
    if n_filled == 0:
        print("No filled rows found -- nothing to score."); return

    human_seq = [human.get(k) for k in order]

    def agreement(a, b):
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        if not pairs: return None, 0
        m = sum(1 for x, y in pairs if x.strip().lower() == y.strip().lower())
        return round(100 * m / len(pairs), 1), len(pairs)

    print("\n--- human vs. automated classifier ---")
    pct, n = agreement(human_seq, auto_labels)
    print(f"agreement={pct}% (n={n})")

    for model, labels in llm_labels.items():
        print(f"\n--- human vs. {model} ---")
        pct, n = agreement(human_seq, labels)
        print(f"agreement={pct}% (n={n})")
        overlap = [(h, l) for h, l in zip(human_seq, labels) if h is not None and l is not None]
        if overlap:
            k = multiclass_kappa([h for h, _ in overlap], [l for _, l in overlap])
            print(f"kappa={k}")

if __name__ == "__main__":
    main()
