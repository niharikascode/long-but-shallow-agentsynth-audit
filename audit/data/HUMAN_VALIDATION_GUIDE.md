# Human Validation Guide — AgentSynth Audit Classifiers

**What this is:** we audited AgentSynth's released task data using automated
classifiers (keyword rules / text-similarity thresholds). Before trusting those
classifiers' numbers in a research paper, we're checking whether an independent
person, reading only the raw task text with no automated hints, would classify
things the same way. This is the human half of that check — an LLM judge already
ran the same task (results in `validation_results.json`); your independent labels
let us compare human vs. automated vs. LLM agreement three ways.

**Time estimate:** ~40–110 items depending on how many of the 3 tasks you do,
~15–30 seconds each once you're used to the categories → roughly 20–50 minutes per
task, 1–2.5 hours for all three. You do not need to do all three — even one is
useful. If multiple people are available, having 2 people do the *same* task and
comparing their answers is more valuable than 1 person doing all three.

**The one rule that matters: don't peek.** The CSV files do not show you the
automated label — that's deliberate. Don't try to guess "what the script probably
said" and match it; just read the task text and apply the rules below as your own
independent judgment. If you already know how these tasks were generated or have
seen the automated classifier's code, try to set that aside — we want a read of
the text, not a check of the code's logic.

**How to submit:** fill in the `your_label` column (exact category name from the
lists below), `your_confidence_1to5` (1=guessing, 5=certain), and optionally
`your_note` (one sentence, only if something's ambiguous or you want to explain a
judgment call) — directly in the CSV, then send it back. Leave blank cells for
anything you skip; don't guess just to fill every row.

---

## Task 1 — Verifiability Tier
**File:** `blinded_sample_verifiability_tier.csv` (40 items, column: `text`)

**The question:** if you had to write a program to check whether this task was
completed correctly, what *kind* of check would it need to run? Read only the
instruction text and pick exactly one:

| Label | Pick this if... |
|---|---|
| `JUNK` | The task requires solving a CAPTCHA, passing human-verification, or otherwise produces an outcome that can't be checked at all (e.g. the "success state" is literally "got shown a verification screen"). |
| `WEB-STATE` | Completion depends on external, mutable web state — signing up, subscribing, posting a comment, adding to a cart, checking out, booking/reserving something. Nothing is checkable after the fact from a local file. |
| `ARTIFACT (self-contained)` | The task produces a durable local file (spreadsheet, document, slide, image, saved text file) whose final content is fully checkable without needing live web content. |
| `ARTIFACT (web-dependent)` | Same as above, but building the artifact required pulling in live web content (e.g. "look up X online and save it to a file") — the artifact itself is still local and checkable, but you needed the web to know what to put in it. |
| `READ-ONLY` | The task is just to view/observe/report something back — no artifact produced, no state changed anywhere. |
| `MIXED` | The task genuinely requires *both* a durable local artifact *and* a web-state-dependent action (e.g. both save a file *and* complete a purchase) for it to count as done. |

**Worked examples:**
- *"Create and save a spreadsheet named 'BasketballPracticeAttendance.xlsx'..."* → `ARTIFACT (self-contained)` — a local file, no web needed to know what to write.
- *"...add the item to the shopping cart, proceed to checkout, and enter your shipping address."* → `WEB-STATE` — nothing local to check, the "cart" lives on the website.
- *Near-miss:* *"Purchase a refurbished HDTV from Newegg.com... entering shipping address and email"* → still `WEB-STATE`, not `ARTIFACT`, even though it feels like it "produces an order" — the order state isn't a local file you can inspect.

**Boundary rule:** if the task both writes a local file *and* requires a web
purchase/signup to get there, that's `MIXED`, not `ARTIFACT`.

---

## Task 2 — Ladder-Escalation Genuineness
**File:** `blinded_sample_ladder_escalation_genuineness.csv` (31 items, columns: `l1`, `l6`)

**Background:** each AgentSynth task family has 6 difficulty "rungs" — rung 1 is
the simplest version, rung 6 is the "official" hardest/final version. You're shown
rung 1 (`l1`) and rung 6 (`l6`) for the same family. The question: does rung 6
represent *genuinely new* difficulty, or is it mostly the same task restated with
extra words?

| Label | Pick this if... |
|---|---|
| `genuine` | Rung 6 requires meaningfully more or different steps, apps, or information than rung 1 — not just a longer description of the same single act. |
| `partial` | Rung 6 adds *some* real new sub-step, but a large fraction of its text just restates rung 1's content. |
| `collapsed` | Rung 6 is substantively the same single action as rung 1, just reworded or with cosmetic detail bolted on. |
| `UNSCORABLE` | Rung 1's text is empty, literally `"NONE"`, or not in English — don't try to score these, they're a different (known) data problem, not a genuine escalation question. |

**Worked examples:**
- Rung 1: *"Find out when the next episode of EastEnders will air using Google search."* → Rung 6: *"Create a new calendar event titled 'EastEnders'... scheduled to start at 19:01 on Wednesday, May 14, 2025..."* → `genuine` — a different app (calendar) and new concrete information not in rung 1.
- Rung 1: *"Open the YouTube homepage in a web browser."* → Rung 6: identical text → `collapsed`.
- Rung 1: *"Create a new LibreOffice Writer document and add a centered title: 'Top 5 Navy-Themed Military History Movies'."* → Rung 6: same, plus *"Below the title, add 'The Hunt for Red October' as the first item in the list."* → `partial` — one real new sub-step on top of a mostly-restated rung 1.

**Boundary rule:** if in doubt between `genuine` and `partial`, ask: does rung 6
require information or an action *type* that's completely absent from rung 1? If
yes and it's substantial, `genuine`; if it's minor, `partial`.

---

## Task 3 — Contamination Severity
**File:** `blinded_sample_contamination_severity.csv` (39 items, columns: `task_history_original_preview`, `task_history_preview`)

**Background:** these are subtasks where the generating AI agent ran out of its
action budget before finishing. When that happens, the pipeline doesn't discard
the failed attempt or retry it — it writes a *new* description of whatever the
agent actually did, replacing the original plan. You're shown both: what was
originally asked for (`task_history_original_preview`) and what got written down
instead (`task_history_preview`). Classify how badly they diverge:

| Label | Pick this if... |
|---|---|
| `cosmetic` | Same underlying request, just reworded — you'd say these describe the same subtask. |
| `partial` | Overlapping topic/app, but the rewrite drops or changes a meaningful part of what was actually asked for. |
| `total` | The rewrite describes a substantively different action, or collapsed to `"NONE"` — no meaningful connection to the original ask. |

**Worked examples:**
- Original: *"Draft a short anonymous incident report regarding a medication error using LibreOffice..."* → Rewrite: *"Create a medication error incident report in LibreOffice Writer, and save the document..."* → `cosmetic`.
- Original: *"Copy a key argument against the effectiveness of biodiversity regulations from the..."* → Rewrite: `"NONE"` → `total`.
- *Tricky one, easy to under-rate:* Original: *"Add a bullet point summarizing a key argument against biodiversity regulations... to the current slide in LibreOffice Impress."* → Rewrite: *"Change the title text of the first slide in a LibreOffice Impress presentation to '18'."* → `total`, **not** `partial` — both mention LibreOffice Impress and "slide," so it looks related at a glance, but the actual requested action (add argumentative bullet content) is completely replaced by an unrelated title edit to an unexplained literal `'18'`.

**Boundary rule:** mentioning the same app or topic is *not* enough for
`cosmetic`/`partial` — check whether the actual requested action survives, not
just the vocabulary.

---

## Why the categories are worded this carefully

We're not asking you to invent a new standard — the definitions above are the same
rules our automated classifiers were built on (for Task 1) or the same statistical
thresholds re-expressed in words (for Tasks 2–3). The point of this exercise is
specifically to catch cases where the *automated* rule and a careful *human* read
disagree — that disagreement is itself useful data, not something to avoid. If a
task feels genuinely ambiguous to you, that's worth noting (`your_note` column),
not resolving by second-guessing what the "right" answer is supposed to be.

## What we'll do with your labels

We compute: (1) raw agreement % between your labels and the automated classifier,
same as we did for the LLM judges, (2) if 2+ people do the same task, agreement
between people (a sanity check that the categories are well-defined, not just that
the classifier is right or wrong), (3) all of this gets reported plainly in the
paper's methodology, including if agreement turns out to be low — that's a
legitimate finding about the classifier's limits, not a failed exercise.
