"""Count held physical coverage from sealed chronological Cube1 replay releases."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .contact_sampler import STRATA, chronological_strata
from .dataset import PhysicalRun, read_json
from .train import write_json

def group_count(run, horizon):
    data = run.data
    strata = chronological_strata(data, horizon)
    first = data["current_contact_mode"][:len(strata)]
    ends = data["end_contact_mode"].unfold(0, horizon, 1)
    known = ((strata >= 0) & data["current_contact_known"][:len(strata)]
             & data["contact_label_valid"].unfold(0, horizon, 1).all(-1))
    left = (ends & 1) != 0
    right = (ends & 2) != 0
    prev_modes = torch.cat((first[..., None], ends[..., :-1]), dim=-1)
    prev_right = (prev_modes & 2) != 0
    starts = known & (first == 2)
    flags = {
        "labels_known": known, "start_right": starts,
        "start_right_switches": starts & (ends != first[..., None]).any(-1),
        "right_onset": known & (~prev_right & right).any(-1),
        "right_release": known & (prev_right & ~right).any(-1),
        "right_recontact": known & (prev_right & ~right).any(-1)
        & ((prev_right & ~right).long().cumsum(-1).gt(0) & ~prev_right & right).any(-1),
        "left_to_right_load": known & (((prev_modes == 1) & (ends == 2)).any(-1)
                                      | (((prev_modes == 1) & (ends == 3)).long().cumsum(-1).gt(0) & (ends == 2)).any(-1)),
        "right_to_left_load": known & (((prev_modes == 2) & (ends == 1)).any(-1)
                                      | (((prev_modes == 2) & (ends == 3)).long().cumsum(-1).gt(0) & (ends == 1)).any(-1)),
        "any_bilateral": known & (left & right).any(-1),
        "contact_switch": known & (ends != first[..., None]).any(-1),
    }
    flags.update({name: strata == i for i, name in enumerate(STRATA)})
    episode = data["episode_id"][:len(strata)]
    return {name: dict(windows=int(mask.sum()), episodes=int(episode[mask].unique().numel()))
            for name, mask in flags.items()}

def audit(roots):
    runs, namespaces = [], set()
    totals = {str(h): Counter() for h in (4, 8)}
    for path in roots:
        m = read_json(path / "manifest.json")
        run = PhysicalRun(path, m["split"], "cpu")
        if m["episode_prefix"] in namespaces:
            raise ValueError("Physical releases share an episode namespace")
        namespaces.add(m["episode_prefix"])
        by_h = {str(h): group_count(run, h) for h in (4, 8)}
        for h, groups in by_h.items():
            totals[h].update({name: row["windows"] for name, row in groups.items()})
        runs.append(dict(path=str(path), run_id=m["run_id"], split=m["split"],
                         valid_transitions=m["valid_transitions"], controls=m["attempted_controls"],
                         manifest_sha256=run.manifest_sha256, horizons=by_h))
    return dict(releases=runs, total_windows=totals, actual_controls=sum(r["controls"] for r in runs),
                valid_transitions=sum(r["valid_transitions"] for r in runs))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.replay)
    write_json(args.output, result)
    for h, values in result["total_windows"].items():
        print(h, dict(values), flush=True)

if __name__ == "__main__":
    main()
