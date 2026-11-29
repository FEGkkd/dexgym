#!/usr/bin/env python3
"""Recompute grouped Actor gradient participation from a trusted smoke checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json


GROUPS = (("left_arm", 0, 7), ("right_arm", 7, 14), ("left_hand", 14, 34), ("right_hand", 34, 54))


def verify(checkpoint, receipt):
    evidence = json.loads(receipt.read_bytes())
    digest = file_sha(checkpoint)
    if digest != evidence["checkpoint_sha256"] or evidence["optimizer_updates"]["actor"] != 1:
        raise ValueError("Expected the recorded trusted single-update smoke checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["task_id"] == evidence["task_id"]
    actor = payload["optimizers"]["actor"]
    params = {i: g for g in actor["param_groups"] for i in g["params"]}
    if len(actor["param_groups"]) != 1:
        raise ValueError("Expected one optimizer group with the plain Actor parameter order")
    actor_tensors = payload["modules"]["actor"]
    named = [name for name in actor_tensors if name.startswith(("trunk.", "heads."))]
    by_name = dict(zip(named, actor["param_groups"][0]["params"], strict=True))
    evidence = {}
    for head, (name, start, stop) in enumerate(GROUPS):
        layer = f"heads.{head}.weight"
        index = by_name[layer]
        output = actor["state"][index]
        if int(output["step"]) != 1 or tuple(actor_tensors[layer].shape) != (stop-start, 256):
            raise ValueError(f"Unexpected output layer or optimizer step for {name}")
        gradient = output["exp_avg"] / (1 - params[index]["betas"][0])
        segment = gradient.norm(dim=1)
        if not bool(torch.isfinite(segment).all() and (segment > 0).all()):
            raise ValueError(f"Nonfinite or disconnected Actor gradient in {name}")
        evidence[name] = {"axes": stop-start, "nonzero_axes": int(torch.count_nonzero(segment)),
                          "gradient_norm_min": float(segment.min()), "gradient_norm_max": float(segment.max())}
    return {"checkpoint_sha256": digest, "checkpoint_receipt_sha256": file_sha(receipt), "groups": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "warp", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, {"scope": "DIAGNOSTIC_ONLY",
                         **{lane: verify(path/"smoke_checkpoint.pt", path/"report.json")
                            for lane, path in (("cpu", args.cpu), ("warp", args.warp))}})


if __name__ == "__main__":
    main()
