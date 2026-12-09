"""Discard incomplete or shared CPU/GPU legs before ABAB scoring."""
import importlib.util
import json
from pathlib import Path
import sys

scorer, raw, name = sys.argv[1:]
spec = importlib.util.spec_from_file_location("score_abab", Path(scorer) / "score_abab.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result = module.load_leg(Path(raw), name)
print(json.dumps(result, indent=2))
if not result["fair"]:
    raise SystemExit(75)
if abs(result["unaccounted_fraction"]) > .05:
    raise SystemExit(2)
