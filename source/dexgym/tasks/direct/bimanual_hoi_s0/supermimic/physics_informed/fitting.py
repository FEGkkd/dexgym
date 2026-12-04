"""Matched real-data updates for the extended delta and rigid Cube1 models."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..codec import DELTA_SLICES
from ..contact_qualification import load_contact_cases
from ..qualification import OBJECT_RESPONSE_FLOORS, _response_significant
from .losses import group_wrench_targets, paired_rollout_loss, wrench_loss
from .model import install_physics_informed_model
from .replay import PhysicalWindowMix, load_wrench_replay


class MatchedBranches:
    def __init__(self, sources, manifest, engine, segments, seed):
        device = engine.device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        cases = [load_contact_cases(path, device, split="train", manifest=manifest, require_substeps=True)
                 for path in sources]
        episodes = [set(data["episode"].tolist()) for data in cases]
        if sum(map(len, episodes)) != len(set.union(*episodes)):
            raise ValueError("Matched training sources reuse an episode across files")
        fields = ("start", "auxiliary", "issued", "state", "physical_flags", "solver_match",
                  "expected_hand", "action_excited", "stable_controller", "stable_contact",
                  "temporal_stable_contact", "wrench", "wrench_valid", "wrench_mode")
        case = {field: torch.cat([source[field] for source in cases]) for field in fields}
        flags = case["physical_flags"]
        exactly = case["solver_match"].all(-1)
        valid = ((flags[..., 0] & ~flags[..., 1:].any(-1)) & exactly[:, None, None]).cumprod(1).bool()
        compare = valid.all(-1) & case["action_excited"][:, None]
        compare &= case["stable_controller"] & case["stable_contact"] & case["temporal_stable_contact"]
        actual = case["state"]
        delta = .5 * engine.task.codec.difference(actual[..., 3, :], actual[..., 2, :])
        repeat = engine.task.codec.difference(actual[..., 0, :], actual[..., 1, :])
        strong = torch.stack([
            compare & _response_significant(delta[..., DELTA_SLICES[axis]], repeat[..., DELTA_SLICES[axis]], floor)
            for axis, floor in OBJECT_RESPONSE_FLOORS.items()
        ], dim=-1)
        modes = case["wrench_mode"].long()
        mode_by_hand = torch.stack(((modes & 1) > 0, (modes & 2) > 0), dim=-1)
        label, available, contact = group_wrench_targets(
            case["wrench"], case["wrench_valid"], segments=segments, contact_10=mode_by_hand
        )
        self.data = dict(start=case["start"][:, 0], auxiliary=case["auxiliary"][:, 0],
                         issued=case["issued"][:, :, 2:], state=actual[:, :, 2:], valid=valid[:, :, 2:],
                         response_valid=strong, wrench=label[:, :, 2:], wrench_valid=available[:, :, 2:],
                         contact=contact[:, :, 2:])
        hand = case["expected_hand"]
        self.has_support = strong.flatten(1).any(-1)
        use = (self.data["valid"][:, 0]).all(-1)
        groups = (hand[:, 0] & ~hand[:, 1], ~hand[:, 0] & hand[:, 1], hand[:, 0] & hand[:, 1])
        self.pools = tuple(tuple(mask.nonzero().flatten() for mask in (pool & use & self.has_support, pool & use))
                           for pool in groups)
        if not any(len(eligible) for _, eligible in self.pools):
            raise ValueError("No complete, matched physical branches for fitting")
        self.summary = dict(unique_pairs=int(use.sum()), strong_by_hand=[len(supported) for supported, _ in self.pools],
                            available_by_hand=[len(eligible) for _, eligible in self.pools])

    def sample(self, count, window, sim):
        selected = []
        pools = [pool for pool in self.pools if len(pool[1])]

        def draw(pool, n):
            return pool[torch.randint(len(pool), (n,), generator=self.generator, device=pool.device)]

        drawn = 0
        for index, (supported, all_valid) in enumerate(pools):
            size = count // len(pools) if index < len(pools) - 1 else count - drawn
            drawn += size
            targeted = size // 2 if len(supported) else 0
            selected.extend((draw(supported, targeted), draw(all_valid, size - targeted)) if targeted
                            else (draw(all_valid, size),))
        rows = torch.cat(selected)
        sample = {name: value[rows, :window] if name not in ("start", "auxiliary") else value[rows]
                  for name, value in self.data.items()}
        sample["sim"] = sim[:1].expand(len(rows), -1)
        return {f"pair_{name}": value for name, value in sample.items()}


class AdditionalSupervision:
    """Task-local adapter for the shared Eager/CUDA-graph loss path."""

    def __init__(self, engine, *, wrench_weight=.6, paired_weight=.05):
        self.engine = engine
        self.wrench_weight = wrench_weight
        self.paired_weight = paired_weight

    def step(self, x, u, dynamics, batch, tick):
        forward = getattr(self.engine.wm, "forward_with_aux", None)
        if forward is None:
            state, contacts = self.engine.step_wm(x, u, dynamics)
            return state, contacts, None
        state, contacts, aux = forward(x, u, dynamics)
        valid = batch["wrench_available"][:, tick] & batch["mask"][:, tick, None, None].bool()
        loss, metrics = wrench_loss(aux, batch["wrench_target"][:, tick], valid,
                                    contact=batch["wrench_contact"][:, tick])
        return state, contacts, (loss, metrics)

    def finish(self, batch, steps):
        loss = batch["x"].new_zeros(())
        metrics = {}
        if steps and steps[0] is not None:
            wrench, rows = zip(*steps, strict=True)
            loss = self.wrench_weight * torch.stack(wrench).mean()
            metrics = {name: torch.stack([row[name].float() for row in rows]).mean(0)
                       for name in rows[0]}
            metrics["wrench_loss"] = torch.stack(wrench).mean().detach()
        if "pair_start" in batch:
            pair = {name.removeprefix("pair_"): value for name, value in batch.items() if name.startswith("pair_")}
            extra, stats = paired_rollout_loss(self.engine, pair)
            loss = loss + self.paired_weight * extra
            metrics.update(stats)
            metrics["pair_loss"] = extra.detach()
        return loss, metrics


def load_training_rollout(path, engine, scene, manifest_path, *, split, manifest_sha, storage_device=None):
    pool, receipt = load_wrench_replay(
        path, lambda size: SimpleNamespace(num_envs=size, device=engine.device, physical_env=engine.task.physical),
        storage_device=storage_device or engine.device,
    )
    keys = ("reference_sha256", "teacher_sha256", "scene_sha256", "mesh_sha256", "action", "physics_context")
    if (receipt.get("split") != split or receipt.get("split_manifest_sha256") != manifest_sha
            or any(receipt[name] != scene[name] for name in keys)):
        raise ValueError(f"Measured Replay {path} is outside the declared split or physical contract {manifest_path}")
    return pool


def make_fit(engine, *, variant, spec, segments, backend, pools, paired, args, resume=None):
    install_physics_informed_model(engine, variant, segments=segments, spec=spec)
    if resume is not None:
        engine.load(resume)
    engine.cfg = replace(engine.cfg, wm_window=1, wm_batch=args.batch, kinematic_loss_weight=args.keypoint_weight)
    engine.world_model_supervision = AdditionalSupervision(engine, wrench_weight=args.wrench_weight,
                                                           paired_weight=args.paired_weight)
    engine.wm_gradient_graph = WorldModelGradientGraph(engine) if backend == "cuda_graph" else None
    return FittingPass(engine, pools, paired, segments, args)


class FittingPass:
    def __init__(self, engine, pools, paired, segments, args):
        self.engine = engine
        self.paired = paired
        self.pair_batch = args.pair_batch
        self.batch_size = args.batch
        self.step_count = getattr(args, "start_update", 0)
        self.positions = 0
        self.pair_draws = 0
        generator = torch.Generator(device=engine.device).manual_seed(args.seed + self.step_count + 203)
        self.windows = PhysicalWindowMix(pools, generator, segments=segments, device=engine.device)

    def set_window(self, window):
        self.engine.cfg = replace(self.engine.cfg, wm_window=window)

    def update(self, *, window):
        if self.engine.cfg.wm_window != window:
            self.set_window(window)
        batch = self.windows.sample(self.batch_size, window)
        if self.paired is not None and self.pair_batch:
            batch.update(self.paired.sample(self.pair_batch, window, self.engine.task.simulator_context))
            self.pair_draws += self.pair_batch
        statistics = self.engine.fit_world_model_batch(batch)
        self.step_count += 1
        self.positions += int(statistics["wm_state_positions"].item())
        return statistics
