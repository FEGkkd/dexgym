"""Keep exact-replay sidecars only for the newest checkpoint and the best evaluated ones.

usage: cube1_prune_replays.py RUN_DIR EVAL_LOG [--keep 3] [--pid PID ...]
Score of an evaluated milestone = clean + deploy suite completions (72 cases each). Actors and checkpoints are
kept; only the ~9 GB .replay.pt.zst files of milestones outside the top --keep are deleted. Loops until every
--pid has exited, then makes one last pass.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path


def scores(eval_log):
    clean, deploy = {}, {}
    if not eval_log.exists():
        return {}
    for line in eval_log.read_text(errors="ignore").splitlines():
        if not line.startswith("{") or '"robustness"' not in line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        total = sum(int(re.search(r" complete (\d+)", s).group(1)) for s in record["robustness"])
        (deploy if record.get("deploy") else clean)[record["iteration"]] = total
    return {i: clean[i] + deploy[i] for i in clean if i in deploy}


def prune(run, eval_log, keep):
    replays = {int(p.name[11:16]): p for p in run.glob("checkpoint_?????.replay.pt.zst")}
    if not replays:
        return
    score = scores(eval_log)
    newest = max(replays)
    best = sorted(score, key=lambda i: (-score[i], -i))[:keep]
    for iteration, path in sorted(replays.items()):
        if iteration == newest or iteration in best or iteration not in score:
            continue
        size = path.stat().st_size
        path.unlink()
        print(json.dumps(dict(event="replay_pruned", iteration=iteration, score=score[iteration],
                              gb=round(size / 2**30, 1), kept=sorted(best))), flush=True)


def alive(pid):
    return os.path.exists(f"/proc/{pid}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("eval_log", type=Path)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--pid", type=int, nargs="*", default=[])
    parser.add_argument("--interval", type=float, default=120.)
    args = parser.parse_args()
    while True:
        prune(args.run, args.eval_log, args.keep)
        if args.pid and not any(alive(pid) for pid in args.pid):
            prune(args.run, args.eval_log, args.keep)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
