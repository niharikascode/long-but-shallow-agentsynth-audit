"""
audit_pipeline.py

Pure-Python (stdlib only), deterministic audit of the AgentSynth trajectory
corpus for two known bugs, plus related structural questions:

  A. Step-budget censoring        - does done=False just mean "hit a step cap"?
  B. Label contamination          - does task_history get silently rewritten
                                     to match what happened, whenever done=False?
  C. Contamination severity       - how different is the rewrite from the plan?
     (+ extra) info_history check - is the rewrite closer to the recorded
                                     actual outcome than the original plan was?
  D. Propagation                  - once a rung's original topic is corrupted,
                                     does it resurface in later rungs' plans?
  E. Position dependence          - do A and B rates vary by rung position?
  F. Co-occurrence                - do the two bugs happen on the same rungs?
  G. Verifier agreement           - SKIPPED: no verifier/success/score field
                                     exists anywhere in the released files
                                     (confirmed by a full-corpus key-set scan
                                     of all 1016 files before writing this
                                     script; see _schema_probe.log).
  H. Downstream instruction impact - do the final, user-facing task_levels
                                      strings trace back to a contaminated
                                      rung's rewritten text instead of the
                                      originally-planned topic?

No network calls, no LLM calls, no external embeddings, no randomness.
Every number here is exactly reproducible by re-running this script against
the raw trajectory/<bucket>/<id>.json files.

Usage:
    python3 audit_pipeline.py [trajectory_dir] [out_dir]
    defaults: trajectory_dir=../trajectory  out_dir=. (this analysis/ folder)
"""

import json, re, os, sys, glob, csv, difflib, statistics
from collections import Counter, defaultdict

TRAJ_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agentsynth", "trajectory")
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Tunable constants (documented here so every threshold in the report is
# traceable to one place).
SEV_COSMETIC_GT = 0.70      # combined similarity above this -> "cosmetic" rewrite
SEV_TOTAL_LT = 0.30         # combined similarity below this -> "total" rewrite
MEANINGFUL_OVERLAP = 2      # min # shared keywords to call two texts "about the same thing"
MIN_KEYWORD_LEN = 3         # min token length to count as a keyword
CLICK_RADIUS_PX = 150       # Insight 5: max pairwise distance to call clicks "clustered"
CLICK_CLUSTER_MIN_LEN = 3   # Insight 5: min consecutive clicks to call it a cluster
SCREENSHOT_SAMPLE_SIZE = 25 # Insight 7: file-size sample size

STOPWORDS = set("""
a an the this that these those is are was were be been being
to of in on at for with and or as by from into onto over under
it its it's their they them he she his her you your yours i we
our ours my mine do does did done has have had not no yes if then than so
which what who whom whose when where why how all any both each
few more most other some such only own same can will just also
up down out off again further once there here about above below
between during before after use using used open click select
first second third fourth fifth sixth new add set go get make
""".split())

SCREENSHOT_STRIP = re.compile(r'"screenshots"\s*:\s*\[.*?\]\s*,\s*"done"', re.S)


# ---------------------------------------------------------------------------
# 0. Loading
# ---------------------------------------------------------------------------

def load_family(fp):
    """Parse one trajectory/<bucket>/<id>.json file.

    The released files embed large base64 screenshot payloads that are
    irrelevant to this text-only audit and make full JSON parsing slow, so
    we strip the "screenshots" array with a regex before calling json.loads.
    This is a lossless transformation for every field this audit reads.
    """
    txt = open(fp, encoding="utf-8", errors="replace").read()
    txt = SCREENSHOT_STRIP.sub('"screenshots":[],"done"', txt)
    return json.loads(txt)


def discover_files(traj_dir):
    """Find every per-family trajectory JSON file under trajectory/<bucket>/*.json."""
    subdirs = sorted(
        [d for d in glob.glob(os.path.join(traj_dir, "*"))
         if os.path.isdir(d) and os.path.basename(d).isdigit()],
        key=lambda p: int(os.path.basename(p)))
    files = []
    for sd in subdirs:
        for fp in sorted(glob.glob(os.path.join(sd, "*.json")),
                          key=lambda p: int(os.path.basename(p).split(".")[0])):
            files.append(fp)
    return files


def _coerce_info_history(ih):
    """info_history[i] is usually a plain string, but when the agent
    extracted structured data (e.g. a scoreboard, a review) it is instead a
    nested dict/list. We flatten those to a string via json.dumps so the
    text-similarity functions below always receive a string; the flattened
    form still contains the same keywords for matching purposes."""
    if isinstance(ih, str):
        return ih
    try:
        return json.dumps(ih, ensure_ascii=False)
    except Exception:
        return str(ih)


def build_records(files):
    """Flatten every family file into one dict per rung ("record"), plus a
    per-family metadata dict (currently just persona, which is a family-level
    field, not per-rung).

    Each record carries the raw fields needed by every later section
    (including Insights 4-5, which need the raw actions/commands lists, not
    just their counts), plus family_id/position for joining back to the
    source file. Returns (records, family_meta, bad_files) where bad_files
    lists any file that failed to parse or had an unexpected shape (should
    be empty given the schema scan).
    """
    records = []
    family_meta = {}
    bad_files = []
    for fp in files:
        try:
            d = load_family(fp)
        except Exception as e:
            bad_files.append((fp, str(e)))
            continue
        family_id = int(os.path.basename(fp).split(".")[0])
        family_meta[family_id] = {"persona": d.get("persona", ""), "file": fp}
        n = len(d.get("done", []))
        for i in range(n):
            cmds = d["commands"][i] if i < len(d.get("commands", [])) else []
            acts = d["actions"][i] if i < len(d.get("actions", [])) else []
            rec = {
                "family_id": family_id,
                "file": fp,
                "position": i + 1,                     # 1-indexed rung position
                "done": d["done"][i],
                "action_count": len(cmds),
                "actions_count": len(acts),
                "commands_raw": cmds,
                "task_history": d["task_history"][i] if i < len(d.get("task_history", [])) else "",
                "task_history_original": d["task_history_original"][i] if i < len(d.get("task_history_original", [])) else "",
                "info_history": _coerce_info_history(d["info_history"][i]) if i < len(d.get("info_history", [])) else "",
                "task_level": d["task_levels"][i] if i < len(d.get("task_levels", [])) else "",
                "n_rungs_in_family": n,
            }
            records.append(rec)
    return records, family_meta, bad_files


# ---------------------------------------------------------------------------
# Text utilities (all stdlib, deterministic)
# ---------------------------------------------------------------------------

def tokenize(text):
    """Lowercase word tokens (letters/digits/apostrophes), no external deps."""
    return [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9']*", text or "")]


def keyword_set(text):
    """Non-stopword tokens of length >= MIN_KEYWORD_LEN, as a set.

    This is the 'simple keyword/entity set' used by sections D and H to
    check whether two pieces of text are 'about the same thing' without any
    NLP library: no POS tagging, just stopword removal + a length floor.
    """
    return {t for t in tokenize(text) if len(t) >= MIN_KEYWORD_LEN and t not in STOPWORDS}


def jaccard(a_text, b_text):
    """Token-level Jaccard similarity of two texts' keyword sets."""
    A, B = keyword_set(a_text), keyword_set(b_text)
    if not A and not B:
        return 1.0
    union = A | B
    return len(A & B) / len(union) if union else 0.0


def seq_ratio(a_text, b_text):
    """difflib.SequenceMatcher ratio: character-level similarity, stdlib only."""
    return difflib.SequenceMatcher(None, (a_text or "").strip(), (b_text or "").strip()).ratio()


def combined_similarity(a_text, b_text):
    """Bucketing score for severity tiers: mean of Jaccard and SequenceMatcher.

    Jaccard is robust to word reordering but blind to partial-word edits;
    SequenceMatcher is sensitive to character-level edits but penalized by
    reordering. Averaging balances both failure modes into one auditable
    0..1 score. Both raw components are also reported so this choice is
    inspectable / re-thresholdable without recomputing anything.
    """
    return (jaccard(a_text, b_text) + seq_ratio(a_text, b_text)) / 2


def is_contaminated(rec):
    """The core Section-B flag: does the recorded task description differ
    from what was originally planned, after whitespace stripping?"""
    return rec["task_history"].strip() != rec["task_history_original"].strip()


def is_none_replacement(rec):
    """A stronger sub-case of contamination: the recorded description was
    wiped to the literal placeholder 'NONE' (total content loss, not just a
    rewrite). Reported separately since it's a distinct failure mode."""
    return (rec["task_history"].strip().upper() == "NONE"
            and rec["task_history_original"].strip().upper() != "NONE")


# ---------------------------------------------------------------------------
# Section A - step-budget censoring
# ---------------------------------------------------------------------------

def section_a(records):
    """For every rung, is action_count == the empirically-detected cap among
    done=False rungs? Reports the hit rate and both groups' distributions."""
    fail = [r for r in records if r["done"] is False]
    succ = [r for r in records if r["done"] is True]

    fail_counts = Counter(r["action_count"] for r in fail)
    detected_cap, cap_n = (fail_counts.most_common(1)[0] if fail_counts else (None, 0))
    hit_rate = cap_n / len(fail) if fail else float("nan")

    for r in records:
        r["hit_cap"] = (detected_cap is not None and r["action_count"] == detected_cap)

    def stats(lst):
        if not lst:
            return {}
        return {"min": min(lst), "median": statistics.median(lst),
                "mode": Counter(lst).most_common(1)[0][0], "max": max(lst), "n": len(lst)}

    return {
        "n_done_false": len(fail),
        "n_done_true": len(succ),
        "detected_cap_mode_of_action_count_among_done_false": detected_cap,
        "step_cap_hit_rate_done_false": hit_rate,
        "fail_action_count_distribution": dict(sorted(fail_counts.items())),
        "done_action_count_distribution": dict(sorted(Counter(r["action_count"] for r in succ).items())),
        "fail_action_count_stats": stats([r["action_count"] for r in fail]),
        "done_action_count_stats": stats([r["action_count"] for r in succ]),
    }


# ---------------------------------------------------------------------------
# Section B - label contamination
# ---------------------------------------------------------------------------

def section_b(records):
    """2x2 contingency of done x contaminated, plus the exception list
    (done=False & NOT contaminated, or done=True & contaminated)."""
    for r in records:
        r["contaminated"] = is_contaminated(r)
        r["is_none_replacement"] = is_none_replacement(r)

    table = Counter((r["done"], r["contaminated"]) for r in records)
    n_done_true = sum(1 for r in records if r["done"] is True)
    n_done_false = sum(1 for r in records if r["done"] is False)
    p_contam_given_false = table[(False, True)] / n_done_false if n_done_false else float("nan")
    p_contam_given_true = table[(True, True)] / n_done_true if n_done_true else float("nan")

    exceptions = [r for r in records
                  if (r["done"] is False and not r["contaminated"])
                  or (r["done"] is True and r["contaminated"])]

    result = {
        "contingency_counts": {
            "done_true_contaminated": table[(True, True)],
            "done_true_clean": table[(True, False)],
            "done_false_contaminated": table[(False, True)],
            "done_false_clean": table[(False, False)],
        },
        "contingency_pct_of_total": {
            k: v / len(records) for k, v in {
                "done_true_contaminated": table[(True, True)],
                "done_true_clean": table[(True, False)],
                "done_false_contaminated": table[(False, True)],
                "done_false_clean": table[(False, False)],
            }.items()
        },
        "p_contaminated_given_done_false": p_contam_given_false,
        "p_contaminated_given_done_true": p_contam_given_true,
        "n_exceptions": len(exceptions),
        "n_none_replacements": sum(1 for r in records if r["is_none_replacement"]),
    }
    return result, exceptions


# ---------------------------------------------------------------------------
# Section C - contamination severity (+ info_history cross-check)
# ---------------------------------------------------------------------------

def section_c(records):
    """For every contaminated rung, score how different the rewrite is from
    the plan, bucket into cosmetic/partial/total, and surface the worst 10."""
    contaminated = [r for r in records if r["contaminated"]]
    for r in contaminated:
        r["jaccard_sim"] = jaccard(r["task_history_original"], r["task_history"])
        r["seq_ratio_sim"] = seq_ratio(r["task_history_original"], r["task_history"])
        r["combined_sim"] = (r["jaccard_sim"] + r["seq_ratio_sim"]) / 2
        if r["combined_sim"] > SEV_COSMETIC_GT:
            r["severity"] = "cosmetic"
        elif r["combined_sim"] < SEV_TOTAL_LT:
            r["severity"] = "total"
        else:
            r["severity"] = "partial"

    sev_counts = Counter(r["severity"] for r in contaminated)
    n = len(contaminated)
    worst10 = sorted(contaminated, key=lambda r: r["combined_sim"])[:10]

    result = {
        "thresholds": {"cosmetic_combined_sim_gt": SEV_COSMETIC_GT,
                        "partial_combined_sim_range": [SEV_TOTAL_LT, SEV_COSMETIC_GT],
                        "total_combined_sim_lt": SEV_TOTAL_LT},
        "n_contaminated": n,
        "severity_counts": dict(sev_counts),
        "severity_pct": {k: v / n for k, v in sev_counts.items()} if n else {},
    }
    return result, worst10


def section_c_extra_info_history_check(records):
    """Extra check (not in the original spec, added because info_history
    turned out to be a useful text field): among contaminated rungs, is the
    rewritten task_history closer to the agent's own recorded outcome
    (info_history) than the original plan (task_history_original) was?

    This directly tests the paper-context hypothesis that failed rungs get
    silently rewritten to match whatever actually happened, rather than
    being flagged as a genuine deviation from plan.
    """
    contaminated = [r for r in records if r["contaminated"] and r["info_history"].strip()]
    closer_to_actual = 0
    for r in contaminated:
        sim_history = combined_similarity(r["task_history"], r["info_history"])
        sim_original = combined_similarity(r["task_history_original"], r["info_history"])
        r["sim_history_to_info"] = sim_history
        r["sim_original_to_info"] = sim_original
        r["history_closer_to_actual_outcome"] = sim_history > sim_original
        if r["history_closer_to_actual_outcome"]:
            closer_to_actual += 1
    n = len(contaminated)
    return {
        "n_contaminated_with_nonempty_info_history": n,
        "n_rewrite_closer_to_actual_outcome_than_plan": closer_to_actual,
        "rate_rewrite_closer_to_actual_outcome_than_plan": closer_to_actual / n if n else float("nan"),
    }


# ---------------------------------------------------------------------------
# Section D - propagation
# ---------------------------------------------------------------------------

def group_by_family(records):
    by_family = defaultdict(list)
    for r in records:
        by_family[r["family_id"]].append(r)
    for fam in by_family.values():
        fam.sort(key=lambda r: r["position"])
    return by_family


def section_d(records):
    """For each contaminated rung (with at least one downstream rung), does
    its ORIGINALLY-PLANNED topic (task_history_original keywords) ever
    reappear in a later rung's task_history_original? If not, the original
    thread was permanently lost from the plan ('propagation_rate')."""
    by_family = group_by_family(records)
    cases = []
    for family_id, fam in by_family.items():
        n = len(fam)
        for idx, r in enumerate(fam):
            if not r["contaminated"] or idx == n - 1:
                continue  # no downstream rungs to check
            own_orig_kw = keyword_set(r["task_history_original"])
            if not own_orig_kw:
                continue  # nothing to search for
            reappear_gap = None
            for j in range(idx + 1, n):
                downstream_kw = keyword_set(fam[j]["task_history_original"])
                if len(own_orig_kw & downstream_kw) >= MEANINGFUL_OVERLAP:
                    reappear_gap = j - idx
                    break
            cases.append({"family_id": family_id, "position": r["position"],
                          "reappeared": reappear_gap is not None,
                          "rungs_downstream_to_reappear": reappear_gap})

    total = len(cases)
    lost = sum(1 for c in cases if not c["reappeared"])
    gaps = [c["rungs_downstream_to_reappear"] for c in cases if c["reappeared"]]
    return {
        "meaningful_overlap_threshold_shared_keywords": MEANINGFUL_OVERLAP,
        "n_contaminated_rungs_with_downstream_rungs": total,
        "n_topic_permanently_lost": lost,
        "propagation_rate_topic_lost": lost / total if total else float("nan"),
        "n_topic_reappeared": len(gaps),
        "mean_rungs_downstream_to_reappear": statistics.mean(gaps) if gaps else None,
        "median_rungs_downstream_to_reappear": statistics.median(gaps) if gaps else None,
    }


# ---------------------------------------------------------------------------
# Section E - position dependence
# ---------------------------------------------------------------------------

def _linreg_slope(y_by_x):
    """Least-squares slope of y over x=0..len-1, no numpy required."""
    xs = list(range(len(y_by_x)))
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(y_by_x) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, y_by_x))
    den = sum((x - mean_x) ** 2 for x in xs)
    return num / den if den else 0.0


def section_e(records):
    """Contamination rate and step-cap-hit rate, grouped by rung position
    (1st subtask .. 6th), with a crude linear-trend slope for each."""
    positions = sorted(set(r["position"] for r in records))
    contam_by_pos, cap_by_pos = {}, {}
    for p in positions:
        rs = [r for r in records if r["position"] == p]
        contam_by_pos[p] = sum(1 for r in rs if r["contaminated"]) / len(rs)
        fails = [r for r in rs if r["done"] is False]
        cap_by_pos[p] = (sum(1 for r in fails if r["hit_cap"]) / len(fails)) if fails else None

    def describe_trend(d):
        vals = [d[p] for p in positions if d.get(p) is not None]
        if len(vals) < 2:
            return "insufficient data"
        slope = _linreg_slope(vals)
        direction = "flat" if abs(slope) < 0.005 else ("upward" if slope > 0 else "downward")
        return f"{direction} (least-squares slope={slope:.4f} per position step)"

    return {
        "contamination_rate_by_position": contam_by_pos,
        "step_cap_hit_rate_by_position": cap_by_pos,
        "contamination_trend": describe_trend(contam_by_pos),
        "step_cap_hit_rate_trend": describe_trend(cap_by_pos),
    }


# ---------------------------------------------------------------------------
# Section F - co-occurrence of the two bugs
# ---------------------------------------------------------------------------

def section_f(records):
    """Among done=False rungs: hit_cap x contaminated. Also: what fraction
    of ALL contaminated rungs (any done value) also hit the step cap?"""
    fails = [r for r in records if r["done"] is False]
    table = Counter((r["hit_cap"], r["contaminated"]) for r in fails)
    n = len(fails)
    contaminated_all = [r for r in records if r["contaminated"]]
    frac = (sum(1 for r in contaminated_all if r["hit_cap"]) / len(contaminated_all)) if contaminated_all else float("nan")
    return {
        "n_done_false": n,
        "contingency_counts_among_done_false": {
            "hit_cap_and_contaminated": table[(True, True)],
            "hit_cap_and_clean": table[(True, False)],
            "no_cap_and_contaminated": table[(False, True)],
            "no_cap_and_clean": table[(False, False)],
        },
        "contingency_pct_among_done_false": (
            {k: v / n for k, v in {
                "hit_cap_and_contaminated": table[(True, True)],
                "hit_cap_and_clean": table[(True, False)],
                "no_cap_and_contaminated": table[(False, True)],
                "no_cap_and_clean": table[(False, False)],
            }.items()} if n else {}
        ),
        "fraction_of_all_contaminated_rungs_that_also_hit_cap": frac,
    }


# ---------------------------------------------------------------------------
# Section G - verifier agreement (SKIPPED, documented reason)
# ---------------------------------------------------------------------------

SECTION_G_NOTE = (
    "SKIPPED: no verifier/success/score field exists anywhere in the "
    "released data. Confirmed by a full-corpus key-set scan of all 1016 "
    "trajectory files (single consistent 11-key schema: thoughts, actions, "
    "commands, screenshots, done, task_history, task_history_original, "
    "info_history, persona, summary_task, task_levels -- see "
    "_schema_probe.log) and by inspecting all_tasks.jsonl, whose only keys "
    "are task_level_1..task_level_6. No substitute field was fabricated; "
    "this section is left empty rather than guessing."
)


# ---------------------------------------------------------------------------
# Section H - downstream instruction impact
# ---------------------------------------------------------------------------

def section_h(records):
    """For each family, does any task_levels[j] string trace its content to
    a CONTAMINATED rung's rewritten task_history rather than to the
    family's originally-planned rung-1 topic?

    task_levels[j] (0-indexed) is the level-(j+1) summarized instruction,
    which by construction covers rungs 0..j (increasing difficulty = more
    subtasks folded in). For each contaminated rung k <= j, we compare how
    much task_levels[j] overlaps with rung k's REWRITTEN task_history vs.
    with the family's original rung-1 topic. Four outcomes per (level j,
    rung k) pair:
      - only the contaminated rewrite's keywords are present -> "traced"
      - only the original topic's keywords are present       -> "original"
      - both are present (can't distinguish source)           -> "ambiguous"
      - neither is present                                    -> uninformative, skipped
    A family counts toward the headline number if ANY pair traces to a
    contaminated rung anywhere in its task_levels ladder.
    """
    by_family = group_by_family(records)
    family_flags = {}
    traced_pairs, ambiguous_pairs = [], []

    for family_id, fam in by_family.items():
        n = len(fam)
        rung1_kw = keyword_set(fam[0]["task_history_original"])
        contaminated = [(r["position"] - 1, keyword_set(r["task_history"])) for r in fam if r["contaminated"]]

        family_traced = False
        family_ambiguous = False
        for j in range(n):
            level_kw = keyword_set(fam[j]["task_level"])
            overlap_orig = len(level_kw & rung1_kw)
            orig_present = overlap_orig >= MEANINGFUL_OVERLAP
            for (k, contam_kw) in contaminated:
                if k > j:
                    continue  # level j doesn't include rung k yet
                overlap_contam = len(level_kw & contam_kw)
                contam_present = overlap_contam >= MEANINGFUL_OVERLAP
                if contam_present and not orig_present:
                    family_traced = True
                    traced_pairs.append((family_id, j + 1, k + 1))
                elif contam_present and orig_present:
                    family_ambiguous = True
                    ambiguous_pairs.append((family_id, j + 1, k + 1))
                # (orig_present and not contam_present) -> traces to original plan, fine, not flagged
                # (neither) -> uninformative, skipped

        family_flags[family_id] = {"traces_to_contaminated": family_traced, "ambiguous": family_ambiguous}

    n_fam = len(family_flags)
    n_traced = sum(1 for v in family_flags.values() if v["traces_to_contaminated"])
    n_ambiguous_only = sum(1 for v in family_flags.values() if v["ambiguous"] and not v["traces_to_contaminated"])

    result = {
        "meaningful_overlap_threshold_shared_keywords": MEANINGFUL_OVERLAP,
        "n_families": n_fam,
        "n_families_with_downstream_trace_to_contaminated_rung": n_traced,
        "fraction_of_families_affected": n_traced / n_fam if n_fam else float("nan"),
        "n_families_ambiguous_only_no_clear_trace": n_ambiguous_only,
        "n_traced_level_rung_pairs": len(traced_pairs),
        "n_ambiguous_level_rung_pairs": len(ambiguous_pairs),
    }
    return result, family_flags


# ---------------------------------------------------------------------------
# Insight 4 - actions/commands length consistency
# ---------------------------------------------------------------------------

def section_insight4(records):
    """For every rung, check len(actions) == len(commands) + (1 if done else 0).

    Confirmed against real files before writing this check: done=True rungs
    consistently have exactly one more action than command (a trailing
    pseudo-action with no corresponding pyautogui command -- e.g. a "task
    complete" step), while done=False rungs have equal counts. Rungs where
    `done` is not a bool are flagged as 'malformed_done' rather than
    silently treated as False.
    """
    flagged = []
    for r in records:
        done = r["done"]
        if not isinstance(done, bool):
            status = "malformed_done"
        else:
            expected = r["action_count"] + (1 if done else 0)
            status = "ok" if r["actions_count"] == expected else "mismatch"
        r["length_status"] = status
        r["length_consistent"] = (status == "ok")
        if status != "ok":
            flagged.append(r)

    n = len(records)
    result = {
        "n_rungs_checked": n,
        "n_flagged": len(flagged),
        "pct_flagged": len(flagged) / n if n else float("nan"),
        "flagged_by_status": dict(Counter(r["length_status"] for r in flagged)),
    }
    return result, flagged


# ---------------------------------------------------------------------------
# Insight 5 - grounding-failure signatures in raw commands
# ---------------------------------------------------------------------------

# Command format confirmed against real data before writing this regex (see
# the exploration in this session): every click attempt is either
#   pyautogui.click(x=28, y=65, button='left')
#   pyautogui.doubleClick(x=118, y=467)
# sometimes as part of a compound ';'-joined statement, e.g.
#   "pyautogui.click(x=1117, y=911); pyautogui.scroll(-598)"
# moveTo/dragTo/scroll use the same x=/y= keyword style but are NOT click
# attempts (they're cursor moves, drags, and scrolls), so they're
# deliberately excluded from the "click cluster" grounding-failure signature.
CLICK_COORD_RE = re.compile(r"pyautogui\.(?:click|doubleClick)\(\s*x=(-?\d+)\s*,\s*y=(-?\d+)")


def extract_click_xy(cmd):
    """Return (x, y) if `cmd` contains a click/doubleClick call, else None.
    Non-string commands (observed: a small number of literal `None` entries
    in the raw data) return None rather than raising."""
    if not isinstance(cmd, str):
        return None
    m = CLICK_COORD_RE.search(cmd)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _norm_cmd(c):
    """Comparable representation of a command for duplicate detection.
    Non-string entries (e.g. None) get a distinct repr so they can still be
    compared for equality without crashing on .strip()."""
    return c.strip() if isinstance(c, str) else repr(c)


def find_consecutive_duplicate_runs(commands):
    """Runs of >=2 identical consecutive commands (whitespace-stripped)."""
    runs = []
    i, n = 0, len(commands)
    while i < n:
        j = i
        while j + 1 < n and _norm_cmd(commands[j + 1]) == _norm_cmd(commands[i]):
            j += 1
        if j > i:
            runs.append({"start_idx": i, "end_idx": j, "run_length": j - i + 1,
                         "command": commands[i]})
        i = j + 1
    return runs


def find_click_clusters(commands, radius=CLICK_RADIUS_PX, min_len=CLICK_CLUSTER_MIN_LEN):
    """Runs of >= min_len consecutive click/doubleClick commands (no
    non-click command breaking the run) whose (x,y) points are ALL mutually
    within `radius` px of each other (checked pairwise on admission, so the
    invariant holds for the whole cluster, not just against the first
    point). A non-click command, or a click too far from the current
    cluster, ends the run."""
    clusters = []
    xy = [extract_click_xy(c) for c in commands]
    i, n = 0, len(commands)
    while i < n:
        if xy[i] is None:
            i += 1
            continue
        j = i
        pts = [xy[i]]
        while j + 1 < n and xy[j + 1] is not None:
            cand = xy[j + 1]
            if all(((cand[0] - p[0]) ** 2 + (cand[1] - p[1]) ** 2) ** 0.5 <= radius for p in pts):
                pts.append(cand)
                j += 1
            else:
                break
        if len(pts) >= min_len:
            clusters.append({"start_idx": i, "end_idx": j, "size": len(pts), "points": pts})
        i = j + 1 if j > i else i + 1
    return clusters


def section_insight5(records):
    """Tag every rung with duplicate-command and click-cluster flags, and
    report rates split by done=True/False (hypothesis: these grounding-
    failure signatures should concentrate in done=False rungs)."""
    dup_top, cluster_top = [], []
    for r in records:
        cmds = r["commands_raw"]
        dup_runs = find_consecutive_duplicate_runs(cmds)
        clusters = find_click_clusters(cmds)
        r["has_duplicate_commands"] = len(dup_runs) > 0
        r["max_duplicate_run_length"] = max((x["run_length"] for x in dup_runs), default=0)
        r["click_cluster_count"] = len(clusters)
        r["max_click_cluster_size"] = max((c["size"] for c in clusters), default=0)
        for x in dup_runs:
            dup_top.append({**x, "family_id": r["family_id"], "position": r["position"], "done": r["done"]})
        for c in clusters:
            cluster_top.append({**c, "family_id": r["family_id"], "position": r["position"], "done": r["done"]})

    dup_top.sort(key=lambda x: -x["run_length"])
    cluster_top.sort(key=lambda x: -x["size"])

    def rate_by_done(pred):
        out = {}
        for done_val in (True, False):
            rs = [r for r in records if r["done"] is done_val]
            out[str(done_val)] = (sum(1 for r in rs if pred(r)) / len(rs)) if rs else float("nan")
        return out

    n = len(records)
    n_dup = sum(1 for r in records if r["has_duplicate_commands"])
    n_cluster = sum(1 for r in records if r["click_cluster_count"] > 0)

    result = {
        "click_radius_px": CLICK_RADIUS_PX,
        "click_cluster_min_len": CLICK_CLUSTER_MIN_LEN,
        "n_rungs": n,
        "n_rungs_with_duplicate_commands": n_dup,
        "duplicate_command_rate": n_dup / n if n else float("nan"),
        "duplicate_command_rate_by_done": rate_by_done(lambda r: r["has_duplicate_commands"]),
        "n_rungs_with_click_cluster": n_cluster,
        "click_cluster_rate": n_cluster / n if n else float("nan"),
        "click_cluster_rate_by_done": rate_by_done(lambda r: r["click_cluster_count"] > 0),
    }
    return result, dup_top[:10], cluster_top[:10]


# ---------------------------------------------------------------------------
# Insight 6 - persona composition / stance scan (lexical, not semantic)
# ---------------------------------------------------------------------------

# Starter lexicon as given, plus three additions found while inspecting real
# persona strings in this session (not guessed): "critical" (synonym of
# "critic", seen in e.g. "hyper-critical media analyst"), "advocacy" (noun
# form of "advocate", seen in "supports the project manager's advocacy" --
# does not substring-match "advocate" since they diverge after "advoca"),
# and "opponent" (the natural antonym pairing with "proponent", already in
# the supportive list).
STANCE_LEXICON = {
    "skeptical/against": ["skeptical", "against", "critic", "critical", "oppose", "opponent",
                           "doubt", "distrust", "questioning"],
    "supportive/for": ["support", "advocate", "advocacy", "champion", "favor", "endorse",
                        "believe in", "proponent"],
}


def section_insight6(family_meta):
    """Keyword frequency + lexical stance scan over the per-family `persona`
    field. Explicitly a first-pass lexical method: substring matching, no
    negation handling, no semantics."""
    personas = [(fid, m["persona"] or "") for fid, m in family_meta.items()]

    all_tokens = []
    for _, persona in personas:
        all_tokens.extend(t for t in tokenize(persona) if t not in STOPWORDS and len(t) >= MIN_KEYWORD_LEN)
    top50 = Counter(all_tokens).most_common(50)

    stance_counts = {k: 0 for k in STANCE_LEXICON}
    per_family_rows = []
    for fid, persona in personas:
        low = persona.lower()
        flags = {cat: any(term in low for term in terms) for cat, terms in STANCE_LEXICON.items()}
        for cat, hit in flags.items():
            if hit:
                stance_counts[cat] += 1
        per_family_rows.append({"family_id": fid, "persona": persona, **{
            f"stance_{cat.split('/')[0]}": flags[cat] for cat in STANCE_LEXICON}})

    n = len(personas)
    both = sum(1 for row in per_family_rows
               if all(row[f"stance_{cat.split('/')[0]}"] for cat in STANCE_LEXICON))
    neither = sum(1 for row in per_family_rows
                  if not any(row[f"stance_{cat.split('/')[0]}"] for cat in STANCE_LEXICON))

    result = {
        "note": "LEXICAL FIRST-PASS ONLY -- requires human review before any bias claim is made. "
                "Simple substring matching on a small starter lexicon; no semantic understanding, "
                "no negation handling (e.g. a persona saying 'not skeptical' would still count as "
                "skeptical).",
        "n_families": n,
        "n_unique_personas": len(set(p for _, p in personas)),
        "top50_keywords": top50,
        "stance_lexicon": STANCE_LEXICON,
        "stance_counts": stance_counts,
        "stance_pct": {k: v / n for k, v in stance_counts.items()} if n else {},
        "n_both_stance_categories": both,
        "n_neither_stance_category": neither,
    }
    return result, per_family_rows


# ---------------------------------------------------------------------------
# Insight 7 - screenshot payload dominance (storage/reproducibility caveat)
# ---------------------------------------------------------------------------

def section_insight7(files, total_files_in_corpus, sample_size=SCREENSHOT_SAMPLE_SIZE):
    """Sample `sample_size` files, evenly spaced across the sorted file list
    (deterministic -- no RNG needed for a representative spread), and
    compare raw file size vs. size after stripping the confirmed screenshot
    field. Extrapolates a total-corpus estimate from the full file count
    already established (1016). This is a storage/reproducibility caveat
    for the paper's discussion section, not a defect: the embedded
    screenshots ARE the ground truth for what the agent saw, they just make
    independent pixel-level re-verification of the released files
    expensive.
    """
    if len(files) <= sample_size:
        sample = list(files)
    else:
        step = len(files) / sample_size
        sample = [files[int(i * step)] for i in range(sample_size)]

    rows = []
    for fp in sample:
        raw = open(fp, encoding="utf-8", errors="replace").read()
        raw_size = len(raw.encode("utf-8"))
        stripped = SCREENSHOT_STRIP.sub('"screenshots":[],"done"', raw)
        stripped_size = len(stripped.encode("utf-8"))
        frac = (1 - stripped_size / raw_size) if raw_size else float("nan")
        rows.append({"file": fp, "raw_size_bytes": raw_size, "stripped_size_bytes": stripped_size,
                     "screenshot_fraction_of_filesize": frac})

    fracs = [r["screenshot_fraction_of_filesize"] for r in rows]
    raw_sizes = [r["raw_size_bytes"] for r in rows]
    stripped_sizes = [r["stripped_size_bytes"] for r in rows]
    mean_raw, mean_stripped = statistics.mean(raw_sizes), statistics.mean(stripped_sizes)

    result = {
        "note": "LIMITATION/CAVEAT for the paper's discussion section, not a defect to fix: "
                "screenshots are the ground truth of what the agent saw, but their size makes "
                "independent pixel-level re-verification of the released corpus expensive.",
        "sample_size": len(rows),
        "mean_screenshot_fraction_of_filesize": statistics.mean(fracs),
        "median_screenshot_fraction_of_filesize": statistics.median(fracs),
        "mean_raw_file_size_bytes": mean_raw,
        "mean_stripped_file_size_bytes": mean_stripped,
        "extrapolated_total_files": total_files_in_corpus,
        "extrapolated_total_raw_gb": mean_raw * total_files_in_corpus / 1e9,
        "extrapolated_total_stripped_gb": mean_stripped * total_files_in_corpus / 1e9,
    }
    return result, rows


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_per_rung_csv(records, path):
    fields = ["family_id", "position", "n_rungs_in_family", "done", "action_count", "actions_count",
              "hit_cap", "contaminated", "is_none_replacement", "jaccard_sim", "seq_ratio_sim",
              "combined_sim", "severity", "sim_history_to_info", "sim_original_to_info",
              "history_closer_to_actual_outcome",
              "length_status", "length_consistent",
              "has_duplicate_commands", "max_duplicate_run_length",
              "click_cluster_count", "max_click_cluster_size",
              "task_history_preview", "task_history_original_preview"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            row = dict(r)
            row["task_history_preview"] = r["task_history"][:80]
            row["task_history_original_preview"] = r["task_history_original"][:80]
            w.writerow(row)


def write_exceptions_csv(exceptions, path):
    fields = ["family_id", "position", "done", "contaminated", "task_history", "task_history_original"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in exceptions:
            w.writerow(r)


def write_insight4_csv(flagged, path):
    fields = ["family_id", "position", "file", "done", "length_status", "action_count", "actions_count"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in flagged:
            w.writerow(r)


def write_insight5_csv(dup_top, cluster_top, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "family_id", "position", "done", "start_idx", "end_idx",
                    "run_length_or_size", "command_or_points"])
        for x in dup_top:
            w.writerow(["duplicate_run", x["family_id"], x["position"], x["done"],
                        x["start_idx"], x["end_idx"], x["run_length"], x["command"]])
        for c in cluster_top:
            w.writerow(["click_cluster", c["family_id"], c["position"], c["done"],
                        c["start_idx"], c["end_idx"], c["size"], c["points"]])


def write_insight6_csv(per_family_rows, path):
    fields = ["family_id", "persona", "stance_skeptical", "stance_supportive"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in per_family_rows:
            w.writerow(row)


def write_insight7_csv(rows, path):
    fields = ["file", "raw_size_bytes", "stripped_size_bytes", "screenshot_fraction_of_filesize"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt_pct(x):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{100*x:.2f}%"


def fmt_num(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_report(path, meta, A, B, B_exceptions, C, C_worst10, C_extra, D, E, F, H, H_flags,
                  I4, I4_flagged, I5, I5_dup_top, I5_cluster_top, I6, I7):
    L = []
    def p(s=""):
        L.append(s)

    p("# AgentSynth Corpus Audit: Step-Budget Censoring & Label Contamination")
    p()
    p(f"Trajectory root: `{meta['traj_dir']}`")
    p(f"Files found: {meta['n_files']}  |  Files parsed OK: {meta['n_files'] - len(meta['bad_files'])}  |  "
      f"Bad files: {len(meta['bad_files'])}")
    p(f"Total rungs: {meta['n_records']} (expected {meta['n_files']} families x 6 rungs = {meta['n_files']*6})")
    if meta["bad_files"]:
        p(f"Bad files (first 10): {meta['bad_files'][:10]}")
    p()
    p("All numbers below are exactly reproducible by re-running `audit_pipeline.py` "
      "against the raw files: no LLM calls, no network calls, no randomness.")
    p()

    p("## A. Step-budget censoring rate")
    p()
    p(f"- done=False rungs: {A['n_done_false']}  |  done=True rungs: {A['n_done_true']}")
    p(f"- Empirically detected cap (mode of action_count among done=False rungs): "
      f"**{A['detected_cap_mode_of_action_count_among_done_false']}**")
    p(f"- **step_cap_hit_rate = P(action_count == detected_cap | done=False) = "
      f"{fmt_pct(A['step_cap_hit_rate_done_false'])}**")
    p()
    p(f"- action_count stats | done=False: {A['fail_action_count_stats']}")
    p(f"- action_count stats | done=True:  {A['done_action_count_stats']}")
    p()
    p(f"- Full distribution | done=False: `{A['fail_action_count_distribution']}`")
    p(f"- Full distribution | done=True:  `{A['done_action_count_distribution']}`")
    p()

    p("## B. Label contamination rate")
    p()
    cc = B["contingency_counts"]
    cp = B["contingency_pct_of_total"]
    p("| | contaminated | clean |")
    p("|---|---|---|")
    p(f"| done=True | {cc['done_true_contaminated']} ({fmt_pct(cp['done_true_contaminated'])}) | "
      f"{cc['done_true_clean']} ({fmt_pct(cp['done_true_clean'])}) |")
    p(f"| done=False | {cc['done_false_contaminated']} ({fmt_pct(cp['done_false_contaminated'])}) | "
      f"{cc['done_false_clean']} ({fmt_pct(cp['done_false_clean'])}) |")
    p()
    p(f"- **P(contaminated | done=False) = {fmt_pct(B['p_contaminated_given_done_false'])}**")
    p(f"- **P(contaminated | done=True)  = {fmt_pct(B['p_contaminated_given_done_true'])}**")
    p(f"- Exceptions to the done=False<->contaminated pattern: **{B['n_exceptions']}** "
      f"(full list in `audit_exceptions.csv`)")
    p(f"- Of these, {B['n_none_replacements']} rungs had task_history wiped to the literal "
      f"placeholder 'NONE' (total content loss, not just a rewrite)")
    if B_exceptions:
        p()
        p("Exception sample (up to 10):")
        for r in B_exceptions[:10]:
            p(f"- family {r['family_id']} pos {r['position']}: done={r['done']} "
              f"contaminated={r['contaminated']}  history=`{r['task_history'][:70]}`  "
              f"original=`{r['task_history_original'][:70]}`")
    p()

    p("## C. Contamination severity")
    p()
    p(f"Thresholds (on `combined_sim` = mean of token-Jaccard and difflib SequenceMatcher ratio, "
      f"both computed on `task_history_original` vs `task_history`):")
    p(f"- cosmetic: combined_sim > {C['thresholds']['cosmetic_combined_sim_gt']}")
    p(f"- partial: {C['thresholds']['partial_combined_sim_range'][0]} <= combined_sim <= "
      f"{C['thresholds']['partial_combined_sim_range'][1]}")
    p(f"- total: combined_sim < {C['thresholds']['total_combined_sim_lt']}")
    p()
    p(f"n_contaminated = {C['n_contaminated']}")
    for tier in ["cosmetic", "partial", "total"]:
        cnt = C["severity_counts"].get(tier, 0)
        pct = C["severity_pct"].get(tier, 0)
        p(f"- {tier}: {cnt} ({fmt_pct(pct)})")
    p()
    p("### Extra check: does the rewrite match the recorded actual outcome (info_history) "
      "better than the original plan did?")
    p(f"- n_contaminated rungs with non-empty info_history: {C_extra['n_contaminated_with_nonempty_info_history']}")
    p(f"- of those, rewrite (task_history) closer to info_history than the original plan was: "
      f"{C_extra['n_rewrite_closer_to_actual_outcome_than_plan']} "
      f"(**{fmt_pct(C_extra['rate_rewrite_closer_to_actual_outcome_than_plan'])}**)")
    p("  This directly tests whether the rewrite is a record of what actually happened rather "
      "than an arbitrary corruption.")
    p()
    p("### 10 most severe contaminated examples (lowest combined_sim), full text, not truncated")
    p()
    for i, r in enumerate(C_worst10, 1):
        p(f"**{i}. family {r['family_id']}, position {r['position']}/{r['n_rungs_in_family']}** "
          f"(done={r['done']}, combined_sim={r['combined_sim']:.4f}, "
          f"jaccard={r['jaccard_sim']:.4f}, seq_ratio={r['seq_ratio_sim']:.4f}, severity={r['severity']})")
        p(f"- ORIGINAL PLAN: {r['task_history_original']}")
        p(f"- RECORDED (contaminated): {r['task_history']}")
        p()

    p("## D. Propagation")
    p()
    p(f"Meaningful overlap threshold: >= {D['meaningful_overlap_threshold_shared_keywords']} shared keywords")
    p(f"- Contaminated rungs with at least one downstream rung to check: "
      f"{D['n_contaminated_rungs_with_downstream_rungs']}")
    p(f"- Original topic permanently lost (never reappears downstream): "
      f"{D['n_topic_permanently_lost']} (**propagation_rate = {fmt_pct(D['propagation_rate_topic_lost'])}**)")
    p(f"- Original topic reappears downstream: {D['n_topic_reappeared']} cases "
      f"(mean gap = {fmt_num(D['mean_rungs_downstream_to_reappear'])} rungs, "
      f"median gap = {fmt_num(D['median_rungs_downstream_to_reappear'])} rungs)")
    p()

    p("## E. Position dependence")
    p()
    p("| position | contamination rate | step-cap-hit rate (among done=False) |")
    p("|---|---|---|")
    positions = sorted(E["contamination_rate_by_position"].keys())
    for pos in positions:
        cr = E["contamination_rate_by_position"][pos]
        cap = E["step_cap_hit_rate_by_position"].get(pos)
        p(f"| {pos} | {fmt_pct(cr)} | {fmt_pct(cap)} |")
    p()
    p(f"- Contamination-rate trend across position: **{E['contamination_trend']}**")
    p(f"- Step-cap-hit-rate trend across position: **{E['step_cap_hit_rate_trend']}**")
    p()

    p("## F. Co-occurrence of the two bugs (among done=False rungs)")
    p()
    fc = F["contingency_counts_among_done_false"]
    fp_ = F["contingency_pct_among_done_false"]
    p("| | contaminated | clean |")
    p("|---|---|---|")
    p(f"| hit cap | {fc['hit_cap_and_contaminated']} ({fmt_pct(fp_.get('hit_cap_and_contaminated'))}) | "
      f"{fc['hit_cap_and_clean']} ({fmt_pct(fp_.get('hit_cap_and_clean'))}) |")
    p(f"| did not hit cap | {fc['no_cap_and_contaminated']} ({fmt_pct(fp_.get('no_cap_and_contaminated'))}) | "
      f"{fc['no_cap_and_clean']} ({fmt_pct(fp_.get('no_cap_and_clean'))}) |")
    p()
    p(f"- **Fraction of ALL contaminated rungs (any done value) that also hit the step cap: "
      f"{fmt_pct(F['fraction_of_all_contaminated_rungs_that_also_hit_cap'])}**")
    p()

    p("## G. Verifier agreement")
    p()
    p(SECTION_G_NOTE)
    p()

    p("## H. Downstream instruction impact (headline number)")
    p()
    p(f"Meaningful overlap threshold: >= {H['meaningful_overlap_threshold_shared_keywords']} shared keywords")
    p(f"- Families: {H['n_families']}")
    p(f"- **Families with >=1 task_levels entry tracing to a contaminated rung's rewrite "
      f"(rather than the original rung-1 topic): {H['n_families_with_downstream_trace_to_contaminated_rung']} "
      f"({fmt_pct(H['fraction_of_families_affected'])})**")
    p(f"- Families where the signal was ambiguous (both original and contaminated keywords "
      f"present, source undeterminable) and no clear trace found elsewhere: "
      f"{H['n_families_ambiguous_only_no_clear_trace']}")
    p(f"- Total (level, rung) pairs classified as 'traced to contaminated': {H['n_traced_level_rung_pairs']}")
    p(f"- Total (level, rung) pairs classified as 'ambiguous': {H['n_ambiguous_level_rung_pairs']}")
    p()
    p("_Interpretation: this is a lexical-overlap proxy, not semantic understanding. Ambiguous "
      "cases are reported separately rather than forced into a binary classification, as requested._")
    p()

    p("## Insight 4. Actions/commands length consistency")
    p()
    p("Expected: len(actions) == len(commands) + 1 when done=True (trailing pseudo-action), "
      "len(actions) == len(commands) when done=False. Rungs where `done` is not a bool are "
      "flagged separately as 'malformed_done'.")
    p()
    p(f"- Rungs checked: {I4['n_rungs_checked']}")
    p(f"- **Flagged: {I4['n_flagged']} ({fmt_pct(I4['pct_flagged'])})**")
    p(f"- Breakdown by status: `{I4['flagged_by_status']}`")
    if I4_flagged:
        p()
        p("Flagged examples (full list in `audit_insight4_exceptions.csv`):")
        for r in I4_flagged[:20]:
            p(f"- family {r['family_id']} pos {r['position']} file=`{r['file']}`: "
              f"done={r['done']!r}  status={r['length_status']}  "
              f"action_count(commands)={r['action_count']}  actions_count={r['actions_count']}")
    p()

    p("## Insight 5. Grounding-failure signatures in raw commands")
    p()
    p(f"Duplicate commands: identical consecutive `commands` entries (whitespace-stripped). "
      f"Click clusters: >= {I5['click_cluster_min_len']} consecutive click/doubleClick commands "
      f"whose (x,y) points are all mutually within {I5['click_radius_px']}px.")
    p()
    p(f"- Rungs with >=1 duplicate-command run: {I5['n_rungs_with_duplicate_commands']} "
      f"(**{fmt_pct(I5['duplicate_command_rate'])}** of all rungs)")
    p(f"  - by done: done=True {fmt_pct(I5['duplicate_command_rate_by_done']['True'])}  |  "
      f"done=False {fmt_pct(I5['duplicate_command_rate_by_done']['False'])}")
    p(f"- Rungs with >=1 click cluster: {I5['n_rungs_with_click_cluster']} "
      f"(**{fmt_pct(I5['click_cluster_rate'])}** of all rungs)")
    p(f"  - by done: done=True {fmt_pct(I5['click_cluster_rate_by_done']['True'])}  |  "
      f"done=False {fmt_pct(I5['click_cluster_rate_by_done']['False'])}")
    p()
    p("### 10 longest duplicate-command runs")
    p()
    for i, x in enumerate(I5_dup_top, 1):
        p(f"{i}. family {x['family_id']} pos {x['position']} (done={x['done']}): "
          f"run_length={x['run_length']} idx[{x['start_idx']}:{x['end_idx']}]  "
          f"command=`{x['command']}`")
    p()
    p("### 10 largest click clusters")
    p()
    for i, c in enumerate(I5_cluster_top, 1):
        p(f"{i}. family {c['family_id']} pos {c['position']} (done={c['done']}): "
          f"size={c['size']} idx[{c['start_idx']}:{c['end_idx']}]  points={c['points']}")
    p()

    p("## Insight 6. Persona composition / stance scan")
    p()
    p(f"**{I6['note']}**")
    p()
    p(f"- Families: {I6['n_families']}  |  Unique personas: {I6['n_unique_personas']}")
    p()
    p("Stance lexicon used (starter lexicon + 3 additions found in real persona text, see code "
      "comments for justification):")
    for cat, terms in I6["stance_lexicon"].items():
        p(f"- {cat}: {terms}")
    p()
    p("| stance category | count | % of families |")
    p("|---|---|---|")
    for cat in I6["stance_counts"]:
        p(f"| {cat} | {I6['stance_counts'][cat]} | {fmt_pct(I6['stance_pct'][cat])} |")
    p(f"- Both categories present: {I6['n_both_stance_categories']}  |  "
      f"Neither present: {I6['n_neither_stance_category']}")
    p()
    p("Top 50 keywords across all personas (stopwords removed):")
    p("`" + ", ".join(f"{w}({c})" for w, c in I6["top50_keywords"]) + "`")
    p()

    p("## Insight 7. Screenshot payload dominance (storage/reproducibility)")
    p()
    p(f"**{I7['note']}**")
    p()
    p(f"- Sample size: {I7['sample_size']} files (evenly spaced across the full sorted file list)")
    p(f"- Mean screenshot fraction of file size: **{fmt_pct(I7['mean_screenshot_fraction_of_filesize'])}**")
    p(f"- Median screenshot fraction of file size: {fmt_pct(I7['median_screenshot_fraction_of_filesize'])}")
    p(f"- Mean raw file size: {I7['mean_raw_file_size_bytes']/1e6:.2f} MB  |  "
      f"Mean stripped (text-only) file size: {I7['mean_stripped_file_size_bytes']/1e3:.2f} KB")
    p(f"- Extrapolated to full corpus ({I7['extrapolated_total_files']} files): "
      f"**raw ~{I7['extrapolated_total_raw_gb']:.1f} GB** vs. "
      f"**text-only ~{I7['extrapolated_total_stripped_gb']:.3f} GB**")
    p()

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"[load] discovering files under {TRAJ_DIR} ...")
    files = discover_files(TRAJ_DIR)
    print(f"[load] {len(files)} family files found. Parsing (screenshots stripped)...")
    records, family_meta, bad_files = build_records(files)
    print(f"[load] {len(records)} rungs parsed from {len(files) - len(bad_files)} files "
          f"({len(bad_files)} bad files).")
    if len(files) * 6 != len(records) + sum(0 for _ in bad_files):
        pass  # informational only; exact accounting handled by len(records)

    meta = {"traj_dir": TRAJ_DIR, "n_files": len(files), "n_records": len(records), "bad_files": bad_files}

    print("[A] step-budget censoring ...")
    A = section_a(records)
    print(f"    detected_cap={A['detected_cap_mode_of_action_count_among_done_false']}  "
          f"hit_rate={A['step_cap_hit_rate_done_false']:.4f}")

    print("[B] label contamination ...")
    B, B_exceptions = section_b(records)
    print(f"    P(contam|done=False)={B['p_contaminated_given_done_false']:.4f}  "
          f"P(contam|done=True)={B['p_contaminated_given_done_true']:.4f}  exceptions={B['n_exceptions']}")

    print("[C] contamination severity ...")
    C, C_worst10 = section_c(records)
    print(f"    n_contaminated={C['n_contaminated']}  severity_counts={C['severity_counts']}")
    C_extra = section_c_extra_info_history_check(records)
    print(f"    rewrite closer to actual outcome than plan: "
          f"{fmt_pct(C_extra['rate_rewrite_closer_to_actual_outcome_than_plan'])}")

    print("[D] propagation ...")
    D = section_d(records)
    print(f"    propagation_rate_topic_lost={fmt_pct(D['propagation_rate_topic_lost'])}")

    print("[E] position dependence ...")
    E = section_e(records)
    print(f"    contamination_trend={E['contamination_trend']}")

    print("[F] co-occurrence ...")
    F = section_f(records)
    print(f"    fraction_contaminated_that_also_hit_cap="
          f"{fmt_pct(F['fraction_of_all_contaminated_rungs_that_also_hit_cap'])}")

    print("[G] verifier agreement: skipped (no verifier field in released data)")

    print("[H] downstream instruction impact ...")
    H, H_flags = section_h(records)
    print(f"    fraction_of_families_affected={fmt_pct(H['fraction_of_families_affected'])}")

    print("[Insight 4] actions/commands length consistency ...")
    I4, I4_flagged = section_insight4(records)
    print(f"    flagged={I4['n_flagged']}/{I4['n_rungs_checked']} ({fmt_pct(I4['pct_flagged'])})")

    print("[Insight 5] grounding-failure signatures ...")
    I5, I5_dup_top, I5_cluster_top = section_insight5(records)
    print(f"    dup_rate={fmt_pct(I5['duplicate_command_rate'])}  "
          f"cluster_rate={fmt_pct(I5['click_cluster_rate'])}")

    print("[Insight 6] persona composition / stance scan ...")
    I6, I6_rows = section_insight6(family_meta)
    print(f"    stance_counts={I6['stance_counts']}")

    print("[Insight 7] screenshot payload dominance (sample) ...")
    I7, I7_rows = section_insight7(files, total_files_in_corpus=len(files))
    print(f"    mean_screenshot_fraction={fmt_pct(I7['mean_screenshot_fraction_of_filesize'])}  "
          f"extrapolated_raw_gb={I7['extrapolated_total_raw_gb']:.1f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    per_rung_csv = os.path.join(OUT_DIR, "audit_per_rung.csv")
    exceptions_csv = os.path.join(OUT_DIR, "audit_exceptions.csv")
    report_md = os.path.join(OUT_DIR, "audit_report.md")
    raw_json = os.path.join(OUT_DIR, "audit_results.json")
    i4_csv = os.path.join(OUT_DIR, "audit_insight4_exceptions.csv")
    i5_csv = os.path.join(OUT_DIR, "audit_insight5_top_examples.csv")
    i6_csv = os.path.join(OUT_DIR, "audit_insight6_personas.csv")
    i7_csv = os.path.join(OUT_DIR, "audit_insight7_screenshot_sample.csv")

    print(f"[write] {per_rung_csv}")
    write_per_rung_csv(records, per_rung_csv)
    print(f"[write] {exceptions_csv}")
    write_exceptions_csv(B_exceptions, exceptions_csv)
    print(f"[write] {i4_csv}")
    write_insight4_csv(I4_flagged, i4_csv)
    print(f"[write] {i5_csv}")
    write_insight5_csv(I5_dup_top, I5_cluster_top, i5_csv)
    print(f"[write] {i6_csv}")
    write_insight6_csv(I6_rows, i6_csv)
    print(f"[write] {i7_csv}")
    write_insight7_csv(I7_rows, i7_csv)
    print(f"[write] {report_md}")
    write_report(report_md, meta, A, B, B_exceptions, C, C_worst10, C_extra, D, E, F, H, H_flags,
                 I4, I4_flagged, I5, I5_dup_top, I5_cluster_top, I6, I7)

    print(f"[write] {raw_json}")
    json.dump({
        "meta": {k: v for k, v in meta.items() if k != "bad_files"} | {"bad_files": meta["bad_files"]},
        "A": A, "B": B, "C": C, "C_extra_info_history_check": C_extra,
        "D": D, "E": E, "F": F, "G": SECTION_G_NOTE, "H": H,
        "Insight4": I4, "Insight5": I5, "Insight6": I6, "Insight7": I7,
    }, open(raw_json, "w"), indent=2, default=str)

    # ---- correlation numbers needed for the written analysis (computed here,
    # deterministically, from the same per-rung flags -- not eyeballed) ----
    fails = [r for r in records if r["done"] is False]
    n_fail = len(fails)
    fail_with_grounding = sum(1 for r in fails if r["has_duplicate_commands"] or r["click_cluster_count"] > 0)
    fail_hitcap_and_grounding = sum(1 for r in fails if r["hit_cap"] and
                                     (r["has_duplicate_commands"] or r["click_cluster_count"] > 0))
    contaminated = [r for r in records if r["contaminated"]]
    n_contam = len(contaminated)
    contam_with_grounding = sum(1 for r in contaminated if r["has_duplicate_commands"] or r["click_cluster_count"] > 0)
    clean_done_true = [r for r in records if r["done"] is True and not r["contaminated"]]
    clean_with_grounding = sum(1 for r in clean_done_true if r["has_duplicate_commands"] or r["click_cluster_count"] > 0)

    corr = {
        "n_done_false": n_fail,
        "pct_done_false_with_grounding_signature": (fail_with_grounding / n_fail) if n_fail else None,
        "pct_done_false_hitcap_AND_grounding": (fail_hitcap_and_grounding / n_fail) if n_fail else None,
        "n_contaminated": n_contam,
        "pct_contaminated_with_grounding_signature": (contam_with_grounding / n_contam) if n_contam else None,
        "n_clean_done_true": len(clean_done_true),
        "pct_clean_done_true_with_grounding_signature": (clean_with_grounding / len(clean_done_true)) if clean_done_true else None,
    }
    json.dump(corr, open(os.path.join(OUT_DIR, "audit_correlation_numbers.json"), "w"), indent=2)

    print()
    print("=" * 70)
    print("CONSOLIDATED SUMMARY -- INSIGHTS 1-7")
    print("=" * 70)
    print(f"Rungs analyzed: {len(records)} across {len(files)} families")
    print(f"1/A. Step-cap hit rate (done=False, cap={A['detected_cap_mode_of_action_count_among_done_false']}): "
          f"{fmt_pct(A['step_cap_hit_rate_done_false'])}")
    print(f"2/B. Contamination rate | done=False: {fmt_pct(B['p_contaminated_given_done_false'])}   "
          f"| done=True: {fmt_pct(B['p_contaminated_given_done_true'])}   "
          f"exceptions: {B['n_exceptions']}")
    print(f"     Severity split: {C['severity_pct']}")
    print(f"     Rewrite matches actual outcome (info_history) better than plan: "
          f"{fmt_pct(C_extra['rate_rewrite_closer_to_actual_outcome_than_plan'])}")
    print(f"     Propagation rate (topic permanently lost): {fmt_pct(D['propagation_rate_topic_lost'])}")
    print(f"     Contamination trend by position: {E['contamination_trend']}")
    print(f"     Contaminated rungs that also hit the cap: "
          f"{fmt_pct(F['fraction_of_all_contaminated_rungs_that_also_hit_cap'])}")
    print(f"     Verifier agreement: skipped, no verifier field in released data")
    print(f"     Families affected (task_levels traces to contaminated rung): "
          f"{fmt_pct(H['fraction_of_families_affected'])}")
    print(f"4. Length-consistency flagged: {I4['n_flagged']}/{I4['n_rungs_checked']} "
          f"({fmt_pct(I4['pct_flagged'])})  breakdown={I4['flagged_by_status']}")
    print(f"5. Duplicate-command rate: {fmt_pct(I5['duplicate_command_rate'])}  "
          f"(done=True {fmt_pct(I5['duplicate_command_rate_by_done']['True'])} / "
          f"done=False {fmt_pct(I5['duplicate_command_rate_by_done']['False'])})")
    print(f"   Click-cluster rate: {fmt_pct(I5['click_cluster_rate'])}  "
          f"(done=True {fmt_pct(I5['click_cluster_rate_by_done']['True'])} / "
          f"done=False {fmt_pct(I5['click_cluster_rate_by_done']['False'])})")
    print(f"   done=False rungs with a grounding-failure signature: "
          f"{fmt_pct(corr['pct_done_false_with_grounding_signature'])}  "
          f"(of which also hit the cap: {fmt_pct(corr['pct_done_false_hitcap_AND_grounding'])})")
    print(f"   Contaminated rungs with a grounding-failure signature: "
          f"{fmt_pct(corr['pct_contaminated_with_grounding_signature'])}  vs.  "
          f"clean done=True rungs: {fmt_pct(corr['pct_clean_done_true_with_grounding_signature'])}")
    print(f"6. Persona stance counts: {I6['stance_counts']}  "
          f"(pct: { {k: fmt_pct(v) for k, v in I6['stance_pct'].items()} })  "
          f"[LEXICAL FIRST-PASS ONLY]")
    print(f"7. Mean screenshot fraction of file size: "
          f"{fmt_pct(I7['mean_screenshot_fraction_of_filesize'])}  |  "
          f"extrapolated corpus size: raw ~{I7['extrapolated_total_raw_gb']:.1f} GB vs. "
          f"text-only ~{I7['extrapolated_total_stripped_gb']:.3f} GB  [LIMITATION, not a defect]")
    print("=" * 70)


if __name__ == "__main__":
    main()
