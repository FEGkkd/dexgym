"""Exact real-Warp action quartet data for fitting Cube1 dynamics."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from ..codec import DELTA_SLICES, StateCodec
from ..contact_qualification import load_contact_cases
from ..contact_sampling import EPSILON, SPLITS, _digest
from ..qualification import OBJECT_RESPONSE_FLOORS, _response_significant
from .dataset import digest, read_json


HORIZONS = (1, 2, 4, 8)
RESPONSE_FLOORS = {
    **OBJECT_RESPONSE_FLOORS,
    "object_linear_velocity": .005,
    "object_angular_velocity": .05,
}
FOLLOWUP_ATOL = 2.e-5
HAND_NAMES = ("left", "right", "bilateral")
ACTION_GROUPS = (
    (40, 41, 42, 46, 47, 48, 52, 54, *range(20)),
    (43, 44, 45, 49, 50, 51, 53, 55, *range(20, 40)),
    (56, 57, 58, 59),
)


def targeted_direction_schedule(groups, vectors, capacity):
    """Rotating action directions, weighted toward measured right and bilateral load."""
    hand_mix = (
        (1, 0, 1, 0, 2, 1, 0, 1, 0, 1),
        (0, 1, 0, 2, 0, 1, 0, 1, 0, 2),
        (1, 1, 2, 1, 0, 1, 2, 1, 1, 1),
        (1, 2, 1, 0, 2, 1, 2, 0, 1, 1),
    )
    ordered = []
    offsets = [0] * len(hand_mix)
    axis_offsets = [0] * len(ACTION_GROUPS)
    for group in groups:
        fraction = group[2]["contact_fraction"]
        hand_load = fraction.amax(-1)
        mode = (hand_load[:, 0] > 0).long() + 2 * (hand_load[:, 1] > 0).long()
        priority = fraction.new_tensor((0., 1., 4., 3.))[mode] + .5 * hand_load[:, 1]
        rows = priority.argsort(descending=True, stable=True)
        ordered.append((group, rows.split(capacity), mode.cpu().tolist()))
    packet_count = max((len(parts) for _, parts, _ in ordered), default=0)
    for depth in range(packet_count):
        for group, parts, modes in ordered:
            if depth >= len(parts):
                continue
            selection = parts[depth]
            picked = []
            for row in selection.cpu().tolist():
                mode = modes[row]
                hand = hand_mix[mode][offsets[mode] % len(hand_mix[mode])]
                axes = ACTION_GROUPS[hand]
                picked.append(axes[axis_offsets[hand] % len(axes)])
                offsets[mode] += 1
                axis_offsets[hand] += 1
            yield group, selection, torch.as_tensor(picked, device=vectors.device)


def object_response_covariates(state, supported):
    """World-frame half-span and repeat noise in four object channels."""
    endpoints = torch.where(supported[..., None, None], state, state[:, :1, :1])
    half_span = .5 * StateCodec.difference(endpoints[..., 3, :], endpoints[..., 2, :])
    noise = StateCodec.difference(endpoints[..., 0, :], endpoints[..., 1, :])
    target = torch.stack([half_span[..., DELTA_SLICES[key]] for key in RESPONSE_FLOORS], dim=-2)
    repeat = torch.stack([noise[..., DELTA_SLICES[key]] for key in RESPONSE_FLOORS], dim=-2)
    strong = torch.stack([
        _response_significant(target[..., i, :], repeat[..., i, :], floor)
        for i, floor in enumerate(RESPONSE_FLOORS.values())
    ], dim=-1) & supported[..., None]
    return target, repeat, strong


def _physical_labels(case):
    start, auxiliary = case["start"], case["auxiliary"]
    exact = (case["solver_match"].all(-1) & (start == start[:, :1]).flatten(1).all(-1)
             & (auxiliary == auxiliary[:, :1]).flatten(1).all(-1))
    state, issued = case["state"], case["issued"]
    finite = torch.isfinite(state).flatten(2).all(-1) & torch.isfinite(issued).flatten(2).all(-1)
    mask = case["valid"] & exact[:, None] & finite.long().cumprod(1).bool()
    excited = case["action_excited"][:, None].expand_as(mask)
    contact_unbroken = case["stable_contact"] & case["temporal_stable_contact"]
    smooth = mask & excited & contact_unbroken & case["stable_controller"]
    switch = mask & excited & ~contact_unbroken
    actual = issued[..., 2:, :]
    continuation = (issued[:, 1:] - issued[:, 1:, :1]).abs().flatten(2).amax(-1)
    followup_issued_same = torch.cat((torch.ones_like(mask[:, :1]), continuation <= FOLLOWUP_ATOL), dim=-1)
    followup_issued_same = followup_issued_same.long().cumprod(1).bool() & mask
    _, _, strong = object_response_covariates(state, mask & excited)
    return dict(x=start[:, 0], aux=auxiliary[:, 0], x1=state[..., 2:, :], u=actual, mask=mask,
                excited=excited, smooth=smooth, switch=switch, strong=strong,
                followup_issued_same=followup_issued_same)


def _hand_selections(expected):
    left, right = expected.unbind(-1)
    return left & ~right, right & ~left, left & right


def _coverage(data, case):
    start_mode = (case["initial_contact"] > 0).any(-1)
    current = (case["contact"][:, :, 0] > 0).any(-1)
    starts_right = start_mode[:, 1] & ~start_mode[:, 0]
    starts_both = start_mode.all(-1)
    right_seen = current[..., 1].long().cummax(1).values.bool()
    right_onset = ~start_mode[:, 1:2] & right_seen
    right_release = start_mode[:, 1:2] & (~current[..., 1]).long().cummax(1).values.bool()
    start_unchanged = (current == start_mode[:, None]).all(-1).long().cumprod(1).bool()
    action_group = dict(zip(HAND_NAMES, _hand_selections(case["expected_hand"]), strict=True))
    episode = case["episode"]
    starts = torch.stack((episode, case["start_frame"]), dim=-1)
    all_endpoints = data["mask"][:, 0]
    report = dict(cases=len(episode), exact_valid_cases=int(all_endpoints.sum()),
                  unique_episodes=int(episode[all_endpoints].unique().numel()),
                  unique_snapshots=int(starts[all_endpoints].unique(dim=0).shape[0]),
                  distinct_direction_ids=case["direction_id"][all_endpoints].unique().tolist(),
                  contact_semantics="any region loaded during each measured control interval",
                  response_channels=tuple(RESPONSE_FLOORS), horizons={})
    for horizon in HORIZONS:
        t = horizon - 1
        full = data["mask"][:, t]
        row = dict(complete=int(full.sum()), excited=int((full & data["excited"][:, t]).sum()),
                   same_followup_issued=int(data["followup_issued_same"][:, t].sum()),
                   smooth=int(data["smooth"][:, t].sum()), finite_contact_switch=int(data["switch"][:, t].sum()),
                   interval_right_onset=int((full & right_onset[:, t]).sum()),
                   interval_right_release=int((full & right_release[:, t]).sum()),
                   right_only_stable=int((full & starts_right & start_unchanged[:, t]).sum()),
                   bilateral_stable=int((full & starts_both & start_unchanged[:, t]).sum()),
                   group={})
        for name, group in action_group.items():
            by_channel = data["strong"][:, t]
            smooth = by_channel & (data["smooth"][:, t] & group)[:, None]
            switch = by_channel & (data["switch"][:, t] & group)[:, None]
            row["group"][name] = dict(
                complete=int((full & group).sum()), smooth_strong=smooth.sum(0).tolist(),
                finite_switch_strong=switch.sum(0).tolist(),
                smooth_source_episodes=[int(episode[lane].unique().numel()) for lane in smooth.T],
                switch_source_episodes=[int(episode[lane].unique().numel()) for lane in switch.T],
            )
        report["horizons"][str(horizon)] = row
    return report


class PairedResponseDataset:
    """Thin balanced sampler over real paired branch commands and pre-reset endpoints."""

    _TIME_FIELDS = ("u", "x1", "mask", "excited", "smooth", "switch", "strong")
    _START_FIELDS = ("x", "aux")

    def __init__(self, roots, *, manifest, sim, device, seed, split="train"):
        self.device = torch.device(device)
        self.split = split
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        roots = tuple(Path(root) for root in roots)
        if split not in SPLITS or not roots or len(set(roots)) != len(roots):
            raise ValueError("Expected one or more distinct registered paired physical runs")
        self.sim = torch.as_tensor(sim, dtype=torch.float32, device=self.device).reshape(-1, 10)
        if not len(self.sim) or not bool((self.sim == self.sim[:1]).all()):
            raise ValueError("This campaign requires the same fixed 10D physics context")
        self.sim = self.sim[0]
        per_run, self.receipts, used_episodes = [], [], set()
        scene = None
        for root in roots:
            campaign = read_json(root / "campaign_manifest.json")
            lineage = campaign["scene_identity"]
            identity = {k: lineage[k] for k in ("reference_sha256", "scene_sha256", "teacher_sha256")}
            recorded_sim = torch.as_tensor(lineage["physics_context"], dtype=self.sim.dtype, device=self.device)
            if (identity["reference_sha256"] != manifest["reference_sha256"]
                    or (scene is not None and identity != scene) or not torch.equal(recorded_sim, self.sim)):
                raise ValueError(f"Paired run does not preserve physical reference, scene and context: {root}")
            scene = identity
            case = load_contact_cases(root, "cpu", split=split, manifest=manifest)
            episodes = set(case["episode"].unique().tolist())
            if used_episodes.intersection(episodes):
                raise ValueError("Physical snapshot source episodes repeat across paired runs")
            used_episodes.update(episodes)
            membership = torch.stack((case["episode"], case["start_frame"], case["direction_id"]), dim=-1)
            if len(membership.unique(dim=0)) != len(membership):
                raise ValueError(f"Repeated direction from the same source snapshot in {root}")
            per_run.append({key: value for key, value in case.items() if key not in ("memory", "split")})
            self.receipts.append(dict(
                path=str(root.resolve()), split=split, seed=campaign["seed"], **identity,
                protocol=campaign.get("command_protocol", "one_raw_pulse_branch_redecoded_followup"),
                registration_sha256=digest(root / "registration.json"),
                report_sha256=digest(root / "collection_report.json"),
                branch_files={path.name: digest(path) for path in sorted(root.glob("branches-*.pt"))},
                actual_controls=read_json(root / "collection_report.json")["attempted_controls"],
            ))
        case = {k: torch.cat([part[k] for part in per_run]) for k in per_run[0]}
        labels = _physical_labels(case)
        self.summary = _coverage(labels, case)
        self.episode = case["episode"]
        self.start_frame = case["start_frame"]
        self.direction_id = case["direction_id"]
        self.expected_hand = case["expected_hand"]
        self._draw_counts = torch.zeros(len(self.episode), dtype=torch.long)
        self.data = {k: value.to(self.device) for k, value in labels.items()}
        any_valid = labels["mask"][:, 0]
        strong = labels["strong"][:, :4].any(-1)
        self.pools = []
        for hand in _hand_selections(case["expected_hand"]):
            eligible = any_valid & hand
            if not bool(eligible.any()):
                continue
            smooth = eligible & (labels["smooth"][:, :4] & strong).any(-1)
            switch = eligible & (labels["switch"][:, :4] & strong).any(-1)
            self.pools.append(tuple(mask.nonzero().flatten() for mask in (eligible, smooth, switch)))
        if not self.pools:
            raise ValueError(f"No exactly restored, valid {split} pair can be scored")

    def _select(self, indices, horizon):
        if horizon not in HORIZONS:
            raise ValueError("Preserve H1/H2/H4/H8 physical horizons")
        rows = indices.to(self.device)
        return {k: self.data[k][rows] for k in self._START_FIELDS} | {
            k: self.data[k][rows, :horizon] for k in self._TIME_FIELDS
        } | {
            "sim": self.sim.expand(len(rows), -1),
            "episode": self.episode[indices].to(self.device),
            "direction_id": self.direction_id[indices].to(self.device),
            "expected_hand": self.expected_hand[indices].to(self.device),
            "followup_issued_same": self.data["followup_issued_same"][rows, :horizon],
        }

    def sample(self, batch, horizon=4):
        if self.split != "train" or batch < 1:
            raise ValueError("Only registered train pairs can be sampled for fitting")
        chunks = []
        for i, (all_valid, smooth, switch) in enumerate(self.pools):
            count = batch // len(self.pools) + int(i < batch % len(self.pools))
            smooth_count = count // 4 if len(smooth) else 0
            switch_count = count // 4 if len(switch) else 0
            for pool, n in zip((all_valid, smooth, switch), (count - smooth_count - switch_count,
                                                            smooth_count, switch_count), strict=True):
                if n:
                    chunks.append(pool[torch.randint(len(pool), (n,), generator=self.generator)])
        selected = torch.cat(chunks)
        self._draw_counts.index_add_(0, selected, torch.ones_like(selected))
        return self._select(selected, horizon)

    def all(self, horizon=8):
        """Read immutable evaluation cases without updating the training sampler."""
        return self._select(torch.arange(len(self.episode)), horizon)

    def state_dict(self):
        return dict(generator=self.generator.get_state(), draw_counts=self._draw_counts.clone(),
                    source=[r["branch_files"] for r in self.receipts])

    def load_state_dict(self, values):
        if (values["draw_counts"].shape != self._draw_counts.shape
                or values["source"] != [r["branch_files"] for r in self.receipts]):
            raise ValueError("Paired sampler state belongs to another physical campaign")
        self.generator.set_state(values["generator"].cpu())
        self._draw_counts.copy_(values["draw_counts"])

    def draw_report(self):
        used = self._draw_counts > 0
        snapshots = torch.stack((self.episode[used], self.start_frame[used]), dim=-1)
        return dict(draws=int(self._draw_counts.sum()), unique_cases=int(used.sum()),
                    unique_snapshots=int(snapshots.unique(dim=0).shape[0]),
                    unique_episodes=int(self.episode[used].unique().numel()),
                    max_case_draws=int(self._draw_counts.max()))


def _amplitude_audit(directory, checks):
    reports = []
    for path in sorted(directory.glob("amplitude-*.pt")):
        packet_id = path.stem.split("-")[1]
        first = torch.load(directory / f"branches-{packet_id}.pt", weights_only=True)
        second = torch.load(path, weights_only=True)
        if (not torch.equal(first["source_snapshot_rows"], second["source_snapshot_rows"])
                or not torch.equal(first["direction_id"], second["direction_id"])
                or not torch.equal(first["initial"]["state"], second["initial"]["state"])):
            raise ValueError("Amplitude audit would conflate different action sources")
        entries = []
        for packet in (first, second):
            score, trace = packet["scores"], packet["trace"]
            before = (packet["candidate"]["contact_fraction"] > 0).any(-1)
            observed = (trace["contact_fraction"][:, :, 0] > 0).any(-1)
            temporal = (observed == before[:, None]).all(-1).long().cumprod(1).bool()
            excitation = (score["expected_hand"] == score["actual_excited_hand"]).all(-1)
            good = (temporal & score["continuous_valid"] & score["stable_controller"]
                    & score["unchanged_contact_regions"] & (packet["solver_match"].all(-1) & excitation)[:, None])
            value, _, strong = object_response_covariates(trace["state"], good)
            entries.append((value / packet.get("epsilon", EPSILON), strong))
        reports.append((entries[0][0], entries[1][0], entries[0][1] & entries[1][1]))
    values = dict(requested_packets=checks, measured_packets=len(reports))
    if not reports:
        return values
    reference, alternate, mask = (torch.cat(field) for field in zip(*reports, strict=True))
    rows = {}
    for h, (index, channel) in product(HORIZONS, enumerate(RESPONSE_FLOORS)):
        use = mask[:, h - 1, index]
        a, b = reference[use, h - 1, index], alternate[use, h - 1, index]
        rows.setdefault(str(h), {})[channel] = dict(
            cases=int(use.sum()), cosine_median=float(cosine_similarity(a, b).median()) if len(a) else None,
            amplitude_ratio_median=float((b.norm(dim=-1) / a.norm(dim=-1)).median()) if len(a) else None)
    return values | {"horizons": rows}


def collect(args):
    """Run independently registered physical branches through the unchanged controller."""
    from hashlib import sha256
    from types import SimpleNamespace

    import mujoco
    import numpy as np

    from ..config import make_physical_env
    from ..contact_repair import identity, open_scene, record_run
    from ..contact_sampling import collect_contact_pairs
    from ..evaluate import write_json
    from ..train import module_hash
    from .collection import split_ranges
    from .qualification import _evaluation_task, _nominal_actor

    if torch.device(args.device).type != "cuda" or args.output.exists():
        raise ValueError("Use a new output directory with the qualified Warp backend")
    asset, model, reference, starts = open_scene(args)
    prior = read_json(args.snapshot_receipt)
    serialized = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, serialized)
    recorded = (prior["reference_sha256"], prior["teacher_sha256"], prior["compiled_scene_sha256"], prior["backend"])
    actual = (reference.sha256, digest(args.teacher), sha256(serialized).hexdigest(), "cuda")
    if prior["status"] != "PASS" or not prior["cross_lane_qualified_for_fixture"] or recorded != actual:
        raise ValueError("Repeat-restore receipt does not qualify this Warp scene, teacher and reference")
    manifest = read_json(args.manifest)
    split_ranges(manifest, reference.sha256, reference.num_states)
    task = _evaluation_task(args, asset, reference, starts)
    actor, _ = _nominal_actor(task, args, reference)
    teacher_hash = module_hash(actor)
    engine = SimpleNamespace(task=task, actor=actor, device=task.device)
    probes = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                              device=args.device, seed=args.seed)
    _, measured = collect_contact_pairs(
        engine, probes, manifest, split=args.split, teacher=actor, output=args.output,
        budget=args.budget, episode_offset=args.episode_offset, seed=args.seed,
        direction_schedule=targeted_direction_schedule, capture_unloaded=not args.loaded_only,
        amplitude_packets=args.amplitude_packets,
    )
    if module_hash(actor) != teacher_hash:
        raise ValueError("Frozen collector weights changed during acquisition")
    campaign_args = SimpleNamespace(**(vars(args) | {"operation": "collect-contact"}))
    record_run(args.output, campaign_args, identity(task, asset, reference), diagnostic_only=False,
               command_protocol="one_raw_pulse_branch_redecoded_followup", historical_split_digest=_digest(manifest),
               split_manifest_sha256=digest(args.manifest),
               snapshot_receipt_sha256=digest(args.snapshot_receipt), source_actor_sha256=teacher_hash,
               actor_updates=0, critic_updates=0, new_physical_controls=measured["attempted_controls"])
    data = PairedResponseDataset((args.output,), manifest=manifest, sim=task.simulator_context, device="cpu",
                                 seed=args.seed, split=args.split)
    report = dict(collection=measured, coverage=data.summary, receipts=data.receipts,
                  amplitude=_amplitude_audit(args.output, args.amplitude_packets))
    write_json(args.output / "paired_response_report.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    from .qualification import _physical_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    acquire = commands.add_parser("collect-contact", aliases=["collect"])
    for option in ("manifest", "output", "snapshot-receipt"):
        acquire.add_argument(f"--{option}", type=Path, required=True)
    acquire.add_argument("--split", choices=SPLITS, required=True)
    acquire.add_argument("--seed", type=int, required=True)
    acquire.add_argument("--episode-offset", type=int, required=True)
    acquire.add_argument("--num-envs", type=int, default=80)
    acquire.add_argument("--budget", type=int, default=100000)
    acquire.add_argument("--amplitude-packets", type=int, default=4)
    acquire.add_argument("--loaded-only", action="store_true", help="One or both hands loaded for the historical R0 diagnostic")
    _physical_arguments(acquire)
    args = parser.parse_args()
    collect(args)


if __name__ == "__main__":
    main()
