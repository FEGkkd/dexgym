"""Run five 1g frame-zero physical trials per backend with the saved best Actor."""
import argparse
from pathlib import Path
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.remote_online import open_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_campaign import Campaign


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    run = args.run.resolve()
    if (run / "status").read_text().split()[0] != "paused":
        raise ValueError("Pause training and save the exact recovery state before the paused evaluation")
    torch.set_num_threads(1)
    asset, model, reference, starts = open_scene(run / "input/reference.npz", run / "input/rsi_qualification.json")
    directory = run / "paused_review/evaluation"
    directory.parent.mkdir(exist_ok=True)
    Campaign(run / "learner").finish(asset, model, reference, starts, directory=directory)


if __name__ == "__main__":
    main()
