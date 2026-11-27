"""Extract the small text fields from every AgentSynth trajectory json,
skipping the base64 screenshot payloads. Output: one json line per family."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import (BASE, DATA, RESULTS, PACK, PKG, ZIPDIR, AUDIT_CSV,
                   AUDIT_RESULTS, PIPELINE, ROUND1_SEVERITY, RUNG_TEXT)
import json, zipfile, glob, re

OUT = sys.argv[1] if len(sys.argv) > 1 else RUNG_TEXT

KEEP = ["done", "task_history", "task_history_original", "info_history",
        "commands", "persona", "summary_task", "task_levels", "actions"]

KEY_PAT = re.compile(r'"screenshots"\s*:\s*\[')
WS = " \t\r\n"


def strip_screenshots(text):
    """Remove the screenshots value (a nested list of base64 strings).

    Only strips a genuine top-level key, i.e. one whose preceding
    non-whitespace character is ',' or '{'; the word "screenshots" also
    occurs inside the agent's thoughts text, which must be left alone.
    Base64 payloads contain no brackets, so bracket matching is safe.
    """
    pos = 0
    while True:
        m = KEY_PAT.search(text, pos)
        if not m:
            return text
        k = m.start() - 1
        while k >= 0 and text[k] in WS:
            k -= 1
        if k < 0 or text[k] not in ",{":
            pos = m.end()
            continue
        j = m.end() - 1            # index of the opening bracket
        depth, i, n = 0, j, len(text)
        while i < n:
            c = text[i]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    break
            nxt_o = text.find("[", i + 1)
            nxt_c = text.find("]", i + 1)
            if nxt_c == -1:
                i = n
                break
            i = nxt_c if (nxt_o == -1 or nxt_c < nxt_o) else nxt_o
        if i >= n:
            return text
        text = text[:j + 1] + text[i:]
        pos = j + 2


def main():
    n = 0
    with open(OUT, "w", encoding="utf-8") as out:
        for zp in sorted(glob.glob(os.path.join(ZIPDIR, "*.zip"))):
            with zipfile.ZipFile(zp) as z:
                for name in z.namelist():
                    if not name.endswith(".json"):
                        continue
                    fam = int(os.path.basename(name)[:-5])
                    raw = z.read(name).decode("utf-8", "replace")
                    raw = strip_screenshots(raw)
                    try:
                        d = json.loads(raw)
                    except Exception as e:
                        print("PARSE FAIL", os.path.basename(zp), name, e, file=sys.stderr)
                        continue
                    rec = {"family_id": fam, "zip": os.path.basename(zp)}
                    for k in KEEP:
                        rec[k] = d.get(k)
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
                    if n % 100 == 0:
                        print(n, flush=True)
    print("DONE", n)


main()
