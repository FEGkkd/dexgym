"""Score a locked set of D0 weights on new episodes from familiar reference phases."""

import argparse
import json
from pathlib import Path

import torch

from ..codec import StateCodec
from ..contact_repair import open_scene
from .collection import DEFAULT_LIBRARY, split_ranges
from .dataset import ReplayDataset, digest, read_json
from .qualification import _measure_predictor, _tape, open_loop
from .train import load_world_model, write_json

def evaluate(args):
    lock = read_json(args.model_lock)
    orig = read_json(args.original_split)
    stage = read_json(args.same_split)
    _, scene, reference, _ = open_scene(args)
    original = split_ranges(orig, reference.sha256, reference.num_states)
    new = split_ranges(stage, reference.sha256, reference.num_states)
    if original["train"] != new["qualification"] or lock["manifest"]["sha256"] != digest(args.original_split):
        raise ValueError("The supplemental holdout must use familiar phases and an original formal model lock")
    replay = ReplayDataset([args.replay], "qualification", args.device)
    entry = replay.receipts[0]
    m = replay.runs[0].meta
    if (entry["split_manifest_sha256"] != digest(args.same_split)
            or list(map(tuple, m["reference_ranges"])) != new["qualification"]
            or entry["reference_sha256"] != reference.sha256):
        raise ValueError("Wrong sealed same-stage independent replay")
    tape = replay.fixed_windows(args.count, 8, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({"continuous": _tape(tape)}, args.output / "physical_tapes.pt")
    records = {}
    for name, model in lock["candidates"].items():
        path = Path(model["checkpoint"]["path"])
        if digest(path) != model["checkpoint"]["sha256"]:
            raise ValueError(f"Candidate weights changed after formal lock: {name}")
        network, state = load_world_model(path, scene, args.device)
        ancestry = state["identity"]["train"] + state["identity"]["development"]
        if any(a["manifest_sha256"] == entry["manifest_sha256"] or a["episode_prefix"] == entry["episode_prefix"]
               or a["seed"] == entry["seed"] or a["scene_sha256"] != entry["scene_sha256"] for a in ancestry):
            raise ValueError("The supplemental replay shares identity or seed with model fitting")
        if any(state[k] != 0 for k in ("actor_updates", "critic_updates", "policy_updates")):
            raise ValueError("Candidate violates the policy freeze")
        network.eval()
        score, _ = _measure_predictor(name, lambda w: open_loop(network, w, batch_size=256),
                                      StateCodec(network.features.geometry), {"continuous": tape},
                                      args.output / "predictions")
        records[name] = dict(status="COMPARED", predictions=score, checkpoint_sha256=model["checkpoint"]["sha256"], update=state["update"])
        del network, state
    result = dict(split="supplemental_same_stage_episodes", status="COMPARED",
                  role="new episodes, training reference phases; not a formal qualification gate",
                  primary=lock["primary"], models=records, registration=lock,
                  locked_models_sha256=digest(args.model_lock), replay=entry, seed=args.seed,
                  source_episodes={"continuous": int(tape["episode_id"][:, 0].unique().numel())},
                  cohort_windows={"continuous": len(tape["x"])},
                  actor_updates=0, critic_updates=0, policy_updates=0)
    write_json(args.output / "qualification.json", result)
    print(json.dumps({"status": result["status"], "models": list(records)}), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("model-lock", "original-split", "same-split", "replay", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=58203)
    evaluate(parser.parse_args())

if __name__ == "__main__":
    main()
