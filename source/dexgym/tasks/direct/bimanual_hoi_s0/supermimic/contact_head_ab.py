"""Offline A/B of the D0 world model with and without the auxiliary contact head.

Both arms start from the same trunk initialization, share the frozen normalizers, and are
trained on the very same replay windows from one contact-labelled physical replay (a
``--contact-labels`` or ``--contact-head`` V1-G run). Every ``--holdout-every``-th
environment lane is held out; all metrics use only held-out lanes. No actor is trained.

Acceptance (round5b_contact_head.md, section 6):

* C1 contact F1 (macro over regions with enough positives), open-loop H1 >= 0.85, H8 >= 0.70
* C2 recall of contact onsets (region 0 -> 1), one step from the true state >= 0.60
* C3 median |log1p force error| on in-contact regions, one step >= 0.30 is a failure
* D1 one-step object angular-velocity error P95 on onset intervals: B <= 0.85 x A
* D2 open-loop H8 and H16 object-rotation P95: B <= 0.90 x A, while object position and
  hand keypoint P95 grow by at most 3 %
* D3 (physical finite-difference action response) needs the simulator and is not
  measured here; it is reported as ``null``.

Example::

    python -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_head_ab \\
        --replay runs/contact_labels/checkpoint_00300.replay.pt.zst --output runs/contact_ab
"""

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import nn

from ..assets import load_object_asset
from ..physics import Layout
from ..sim_batch import ObjectSurface, surface_identity
from .basic_dynamics.contact_head import CONTACT_FIELDS, REGION_NAMES, contact_targets
from .basic_dynamics.delta_codec import GROUP_NAMES, GROUP_WIDTHS
from .basic_dynamics.world_model import fit_normalizers, rollout_loss
from .geometry import HandObjectGeometry
from .mesh_distance import MeshSignedDistance
from .online_dynamics import OnlineDynamics, _with_context, d0_losses, prediction_metrics
from .online_replay import OnlineReplay, contact_labels_of

HORIZONS = (1, 8, 16)
ARMS = ("A_baseline", "B_contact_head")
GATES = dict(c1_h1=.85, c1_h8=.70, c2_onset_recall=.60, c3_force_median=.30,
             d1_onset_angular_velocity=.85, d2_rotation=.90, d2_guard=1.03, min_region_positives=100)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_replay(path, device, scratch):
    """Load a raw or zstd-compressed online replay archive with its own run identity."""
    path = Path(path)
    if path.suffix == ".zst":
        raw = Path(scratch) / "replay.pt"
        subprocess.run(["zstd", "-q", "-d", "-f", str(path), "-o", str(raw)], check=True)
        path = raw
    identity = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["identity"]
    if not contact_labels_of(identity):
        raise ValueError("The A/B needs a replay collected with --contact-labels or --contact-head")
    return OnlineReplay.load(path, device=device, identity=identity), identity


def scene_geometry(identity, device):
    """The same hand-object geometry as the training environment (``env.hand_object_geometry``)."""
    physical = identity["physical"]
    asset = load_object_asset(physical["asset_id"])
    model = asset.load_model()
    layout = Layout(model, object_asset=asset)
    if surface_identity(model, layout) != physical.get("object_surface"):
        raise ValueError("The replay was measured on another object surface than this checkout selects")
    distance = None if physical["asset_id"] == "cube1" else MeshSignedDistance(ObjectSurface(model, layout, device))
    geometry = HandObjectGeometry(model, mesh_distance=distance).to(device)
    context = torch.tensor(physical["physics_context"], dtype=torch.float32, device=device)
    return model, geometry, context.expand(physical["num_envs"], -1).contiguous()


def sample_lanes(replay, keep, count, window):
    """Replay windows whose environment lane is selected by ``keep``."""
    parts, remaining = [], count
    while remaining > 0:
        draw = replay.sample(max(64, int(remaining / max(float(keep.float().mean()), 1e-3) * 1.2)), window)
        rows = keep[draw["env"]].nonzero(as_tuple=True)[0][:remaining]
        parts.append({name: value[rows] for name, value in draw.items()})
        remaining -= len(rows)
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def normalizer_batches(replay, keep, transitions, batch_size, seed):
    """A fixed random subset of single transitions from the selected lanes."""
    replay.flush()
    population = replay.size * replay.num_envs
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randperm(population, generator=generator)
    ids = ids[keep.cpu()[ids.remainder(replay.num_envs)]][:transitions]
    fields = ("x", "x1", "u", "aux", "safety_failure", *CONTACT_FIELDS)
    for start in range(0, len(ids), batch_size):
        chunk = replay._indices(ids[start:start + batch_size])
        batch = {name: replay._take(name, chunk) for name in fields}
        batch["mask"] = replay._take("valid", chunk)
        batch["env"] = chunk.remainder(replay.num_envs)
        yield replay._transfer(batch)


def one_step(wm, batch, context):
    """Teacher-forced H1 at every window position, with the onset labels it needs."""
    flat = {name: batch[name].flatten(0, 1)[:, None] for name in ("x", "x1", "u", "aux", *CONTACT_FIELDS)}
    flat["mask"] = batch["mask"].flatten(0, 1)[:, None]
    flat["env"] = batch["env"][:, None].expand_as(batch["mask"]).flatten()
    if "gravity_z" in batch:
        flat["gravity_z"] = batch["gravity_z"].flatten(0, 1)[:, None]
    flat = _with_context(flat, context)
    head = wm.contact_head is not None
    _, _, predicted, mask, *contact = rollout_loss(wm, flat, return_rollout=True, return_contact=head)
    error = wm.codec.state_error(predicted[:, 0], flat["x1"][:, 0])
    groups = dict(zip(GROUP_NAMES, error.split(GROUP_WIDTHS, dim=-1), strict=True))
    shape = batch["mask"].shape
    angular = groups["object_angular_velocity"].norm(dim=-1).reshape(shape)
    truth, force = contact_targets(batch)
    truth = truth.bool()
    onset = torch.zeros_like(truth)
    onset[:, 1:] = truth[:, 1:] & ~truth[:, :-1] & batch["mask"][:, :-1, None]
    onset &= batch["mask"][..., None]
    result = dict(onset_intervals=int(onset.any(-1).sum()), onsets=int(onset.sum()))
    rows = onset.any(-1)
    if rows.any():
        result["onset_angular_velocity_p95"] = float(angular[rows].quantile(.95))
    result["all_angular_velocity_p95"] = float(angular[batch["mask"]].quantile(.95))
    if head:
        logits, log_force = (value[:, 0].reshape(*shape, -1) for value in contact[0])
        if onset.any():
            result["onset_recall"] = float((logits.gt(0.) & onset).sum() / onset.sum())
        positive = truth & batch["mask"][..., None]
        if positive.any():
            result["positive_log1p_force_median_ae"] = float((log_force - force).abs()[positive].median())
    return result


def macro_f1(row, positives):
    values = [row["contact_f1_by_region"][name] for name in REGION_NAMES
              if positives[name] >= GATES["min_region_positives"] and row["contact_f1_by_region"][name] is not None]
    return sum(values) / len(values) if values else None


@torch.no_grad()
def evaluate(wm, batch, context):
    wm.eval()
    try:
        return dict(open_loop=prediction_metrics(wm, batch, context, horizons=HORIZONS),
                    one_step=one_step(wm, batch, context))
    finally:
        wm.train()


def verdict(report, positives):
    a, b = (report[arm] for arm in ARMS)
    rows = {f"h{h}": b["open_loop"][f"h{h}"].get("contact", {}) for h in (1, 8)}
    c1 = {name: (macro_f1(row, positives) if row else None) for name, row in rows.items()}
    checks = dict(
        C1=c1["h1"] is not None and c1["h8"] is not None and c1["h1"] >= GATES["c1_h1"] and c1["h8"] >= GATES["c1_h8"],
        C2=b["one_step"].get("onset_recall", 0.) >= GATES["c2_onset_recall"],
        C3=b["one_step"].get("positive_log1p_force_median_ae", float("inf")) <= GATES["c3_force_median"],
    )
    onset_a, onset_b = (arm["one_step"].get("onset_angular_velocity_p95") for arm in (a, b))
    checks["D1"] = (onset_a is not None and onset_b is not None
                    and onset_b <= GATES["d1_onset_angular_velocity"] * onset_a)
    d2 = []
    for horizon in ("h8", "h16"):
        left, right = a["open_loop"][horizon], b["open_loop"][horizon]
        if not left["physical_windows"] or not right["physical_windows"]:
            d2.append(False)
            continue
        d2.append(right["object_rotation_deg"]["p95"] <= GATES["d2_rotation"] * left["object_rotation_deg"]["p95"]
                  and all(right[key]["p95"] <= GATES["d2_guard"] * left[key]["p95"]
                          for key in ("object_position_mm", "hand_keypoint_mm")))
    checks["D2"] = all(d2)
    checks["D3"] = None
    contact_ok = checks["C1"] and checks["C2"] and checks["C3"]
    dynamics_ok = checks["D1"] and checks["D2"]
    decision = ("adopt contact head in online training (confirm D3 with a physical probe first)"
                if contact_ok and dynamics_ok else
                "keep the head for diagnostics and future contact reward; it does not fix the dynamics"
                if contact_ok else
                "contact is not predictable from the D0 inputs; add fingertip surface features and re-test"
                if not checks["C1"] else "contact head is incomplete (onset or force); inspect per-region rows")
    return dict(checks=checks, contact_f1_macro=c1, gates=GATES, decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", type=Path, required=True, help="Contact-labelled *.replay.pt(.zst) archive")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, default=20000)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--window", type=int, default=8, help="Training window; V1-G uses 8")
    parser.add_argument("--eval-windows", type=int, default=4096)
    parser.add_argument("--holdout-every", type=int, default=10)
    parser.add_argument("--normalizer-transitions", type=int, default=2_000_000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=49)
    args = parser.parse_args()
    if args.updates < 1 or args.eval_interval < 1 or args.holdout_every < 2:
        parser.error("Updates and evaluation interval must be positive, and at least one lane in two trains")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")

    with TemporaryDirectory(prefix=".contact-ab-", dir=args.output) as scratch:
        replay, identity = load_replay(args.replay, device, scratch)
    replay.generator.manual_seed(args.seed + 1)
    model, geometry, context = scene_geometry(identity, device)
    lanes = torch.arange(replay.num_envs, device=device)
    held_out = lanes.remainder(args.holdout_every) == 0
    train_lanes = ~held_out

    torch.manual_seed(args.seed)
    arms = {ARMS[0]: OnlineDynamics(model, device, geometry=geometry)}
    torch.manual_seed(args.seed)
    arms[ARMS[1]] = OnlineDynamics(model, device, geometry=geometry, contact_head=True)
    for (name, value), (_, other) in zip(arms[ARMS[0]].net.state_dict().items(),
                                         arms[ARMS[1]].net.state_dict().items(), strict=True):
        if not torch.equal(value, other):
            raise RuntimeError(f"The two arms must share the trunk initialization ({name})")
    fitted = {}
    for name, wm in arms.items():
        batches = (_with_context(batch, context) for batch in normalizer_batches(
            replay, train_lanes, args.normalizer_transitions, 65536, args.seed))
        fitted[name] = fit_normalizers(wm, batches)
    fused = device.type == "cuda"
    optimizers = {name: torch.optim.Adam(wm.parameters(), lr=args.lr, fused=fused) for name, wm in arms.items()}

    evaluation = sample_lanes(replay, held_out, args.eval_windows, max(HORIZONS))
    truth, _ = contact_targets(evaluation)
    positives = dict(zip(REGION_NAMES, (truth * evaluation["mask"][..., None]).sum((0, 1)).long().tolist(),
                         strict=True))
    provenance = dict(replay=str(args.replay), run_id=identity.get("run_id"), asset_id=identity["physical"]["asset_id"],
                      object_surface=identity["physical"].get("object_surface"), num_envs=replay.num_envs,
                      retained_steps=replay.size, held_out_lanes=int(held_out.sum()),
                      evaluation_windows=args.eval_windows, held_out_positive_intervals_by_region=positives,
                      arguments={key: str(value) for key, value in vars(args).items()},
                      normalizers={name: {key: value for key, value in report.items()
                                          if key.startswith(("fitted", "contact"))} for name, report in fitted.items()})
    _write_json(args.output / "provenance.json", provenance)
    log = (args.output / "training.jsonl").open("a", encoding="utf-8")
    history, since = [], perf_counter()
    for update in range(1, args.updates + 1):
        batch = sample_lanes(replay, train_lanes, args.batch, args.window)
        row = dict(update=update)
        for name, wm in arms.items():
            (loss,), stats = d0_losses(wm, None, batch, context)
            optimizers[name].zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(wm.parameters(), 1.)
            optimizers[name].step()
            row[name] = {key: float(value) for key, value in stats.items() if value.numel() == 1}
            row[name]["gradient_norm"] = float(norm)
        if update % 100 == 0:
            row["elapsed_s"] = perf_counter() - since
            log.write(json.dumps(row) + "\n")
            log.flush()
        if update % args.eval_interval == 0 or update == args.updates:
            report = {name: evaluate(wm, evaluation, context) for name, wm in arms.items()}
            report.update(update=update, elapsed_s=perf_counter() - since)
            report["verdict"] = verdict(report, positives)
            history.append(report)
            _write_json(args.output / "ab_report.json", dict(provenance=provenance, final=report, history=history))
            print(json.dumps(dict(update=update, **report["verdict"]["checks"],
                                  contact_f1_macro=report["verdict"]["contact_f1_macro"])), flush=True)
    log.close()
    for name, wm in arms.items():
        torch.save(deepcopy(wm.state_dict()), args.output / f"{name}.pt")


if __name__ == "__main__":
    main()
