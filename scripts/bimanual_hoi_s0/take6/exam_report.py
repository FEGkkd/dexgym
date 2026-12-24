"""Where the exam runs of a policy are lost.  usage: python3 exam_report.py EXAM.json..."""
import json
import sys

for path in sys.argv[1:]:
    rows = json.load(open(path))["rows"]
    print(path.split("/")[-1])
    for kind in ("full", "start"):
        g = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:5s} ok {sum(r['ok'] for r in g)}/{len(g)}  (start, lost at, ended at, why):",
              sorted((r["start"], r["lost"], r["last"], r["failure"] or f"end {r['end_deg']:.0f} deg") for r in g if not r["ok"]))
