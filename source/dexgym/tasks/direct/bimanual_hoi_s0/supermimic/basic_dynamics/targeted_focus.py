"""Register train-only RSI starts with measured recurrent right-hand support."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from .collection import BEHAVIORS
from .contact_sampler import STRATA, chronological_strata
from .dataset import PhysicalRun, read_json
from .train import write_json

def summarize(run):
    data = run.data
    episode = data["episode_id"]
    ticks = torch.arange(len(episode), dtype=torch.int32)[:, None].expand_as(episode)
    changed = torch.cat((torch.ones_like(episode[:1], dtype=torch.bool), episode[1:] != episode[:-1]))
    first = torch.where(changed, ticks, 0).cummax(0).values.long()
    roots = torch.gather(data["cursor"], 0, first)
    groups = roots * len(BEHAVIORS) + data["behavior"].long()
    reference_span = max(hi for ranges in run.meta["split_ranges"].values() for _, hi in ranges)
    size = run.meta.get("source_reference_states", reference_span) * len(BEHAVIORS)
    count = torch.zeros((5, size), dtype=torch.long)
    legal = torch.as_tensor(run.meta["start_ids"], dtype=roots.dtype)
    actual_reset = changed & data["valid"] & torch.isin(data["cursor"], legal)
    count[0] = torch.bincount(groups[actual_reset], minlength=size)
    for i, horizon in enumerate((4, 8)):
        code = chronological_strata(data, horizon)
        valid = code == STRATA.index("right_stable")
        selected = groups[:len(code)][valid]
        hit = torch.stack((selected, episode[:len(code)][valid]), -1).unique(dim=0)
        count[1 + i * 2] = torch.bincount(selected, minlength=size)
        count[2 + i * 2] = torch.bincount(hit[:, 0], minlength=size)
    return count

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", nargs="+", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    aggregate, sources = None, []
    for path in args.replay:
        run = PhysicalRun(path, "train", "cpu")
        totals = summarize(run)
        aggregate = totals if aggregate is None else aggregate + totals
        m = run.meta
        sources.append(dict(manifest_sha256=run.manifest_sha256, run_id=m["run_id"], seed=m["seed"],
                            scene_sha256=m["scene_sha256"], reference_sha256=m["reference_sha256"]))
        del run
    refs = {p["reference_sha256"] for p in sources}
    if len(refs) != 1 or len({p["scene_sha256"] for p in sources}) != 1:
        raise ValueError("Train replay contracts differ")
    by_behavior = defaultdict(list)
    for code, row in enumerate(aggregate.T.tolist()):
        episodes, h4, hit4, h8, hit8 = row
        frame, behavior = divmod(code, len(BEHAVIORS))
        if episodes >= 30 and hit4 >= 3:
            by_behavior[behavior].append(dict(frame=frame, episodes=episodes, h4_windows=h4, h4_hit_episodes=hit4,
                                               h8_windows=h8, h8_hit_episodes=hit8, score=(hit4 + hit8) / (episodes + 30)))
    for b in by_behavior:
        by_behavior[b].sort(key=lambda row: (-row["score"], row["frame"]))
    if not by_behavior:
        raise ValueError("No verified repeated right-stable reset from historical training")
    k = max(by_behavior, key=lambda i: sum(row["score"] for row in by_behavior[i][:8]))
    rows = by_behavior[k][:8]
    result = dict(split="train", reference_sha256=refs.pop(), minimum_eligible_episodes=30,
                  source_receipts=sources, selection="descending distinct-episode H4/H8 successes per prior reset",
                  behavior=BEHAVIORS[k], frames=[row["frame"] for row in rows], selected=rows,
                  fractions=[float(i == k) for i in range(len(BEHAVIORS))])
    write_json(args.output, result)
    print(result, flush=True)

if __name__ == "__main__":
    main()
