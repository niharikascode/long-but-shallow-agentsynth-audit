# Round-2 severity annotation (second annotator)

You will see pairs of task descriptions from an automatically generated
benchmark. `original_label` is the task the system originally planned for a
step. `recorded_label` is the description the release actually stores for that
step. FULL text is shown; nothing is truncated.

Label each item with exactly one of:

- `cosmetic`  - the recorded label describes the same task as the original.
  Wording, ordering or detail may differ, but a person given either text would
  try to do the same thing.
- `partial`   - the recorded label keeps part of the original goal but drops,
  adds or changes a requirement, so the two are no longer interchangeable.
- `total`     - the recorded label describes a different task. The link to the
  original goal is gone (including the literal text `NONE`).

Also record confidence 1-5 and, where useful, a one-line note.

Do not try to guess what the automated classifier said; some items are included
precisely because they sit near its thresholds, and some are controls where no
rewrite occurred at all. Judge only the two texts in front of you.
