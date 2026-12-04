"""Train Cube1 dynamics from sealed real transition shards with no policy optimization."""

import argparse
import copy
import json
import math
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from ..codec import StateCodec
from ..contact_repair import open_scene
from ..qualification import PREDICTION_LIMITS, _prediction_errors
from .collection import DEFAULT_LIBRARY
from .dataset import ReplayDataset, check_isolation, digest, read_json
from .world_model import build_model, fit_normalizers, rollout_loss


def write_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def emit(output, kind, **fields):
    row = json.dumps(dict(phase=kind, **fields), allow_nan=False)
    with (output / "train.jsonl").open("a", encoding="utf-8") as file:
        file.write(row + "\n")
    print(row, flush=True)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def model_arguments(config):
    keys = ("variant", "feature_mode", "control_error", "hidden", "d1_velocity", "input_std_floor")
    return {key: config[key] for key in keys}


def load_world_model(path, mujoco_model, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(mujoco_model, **model_arguments(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, checkpoint


def effective_command(x, auxiliary, issued, valid):
    return torch.where(valid[:, None], issued, torch.cat((x[:, :40], auxiliary), dim=-1))


@torch.no_grad()
def development(model, codec, windows, horizon):
    """Fixed, real issued-command tape used for selection before opening final qualification."""
    model.eval()
    x, auxiliary = windows["x"][:, 0], windows["aux"][:, 0]
    report = {}
    for tick in range(horizon):
        valid = windows["mask"][:, tick]
        command = effective_command(x, auxiliary, windows["u"][:, tick], valid)
        x = model(x, command, auxiliary, windows["sim"])
        auxiliary = command[:, 40:]
        h = tick + 1
        if h not in (1, 2, 4, 8, 16, 32):
            continue
        measured = windows["x1"][:, tick]
        if not valid.any():
            if h <= 4:
                raise ValueError("Development release has no complete four-step prediction window")
            break
        errors = _prediction_errors(codec, x[valid], measured[valid], codec.decode(measured[valid]))
        mode = windows["contact_mode"][valid, tick]
        event = windows["contact_events"][valid, :h].int()
        switched = (windows["contact_mode"][valid, :h] != mode[:, None]).any(-1)
        switched |= ((event & ((1 << 8) | (1 << 9) | (1 << 10))) != 0).any(-1)
        difficult = windows["penetration_m"][valid, :h].flatten(1).amax(-1) >= .002
        difficult |= windows["task_failure"][valid, :h].any(-1)
        groups = {"all": torch.ones_like(mode, dtype=torch.bool), "loaded": mode > 0,
                  "cold": windows["distribution"][valid, 0] == 2, "no_contact": mode == 0,
                  "left_only": mode == 1, "right_only": mode == 2, "both": mode == 3,
                  "contact_switch": switched, "difficult": difficult | switched}
        stats = {}
        for group, selection in groups.items():
            stats[group] = {}
            for metric, error in errors.items():
                selected = error[selection]
                finite = selected[torch.isfinite(selected)]
                stats[group][metric] = {"count": len(finite), "nonfinite": len(selected) - len(finite),
                                        "rms": float(finite.square().mean().sqrt()) if len(finite) else None,
                                        "p95": float(torch.quantile(finite, .95)) if len(finite) else None}
        report[str(h)] = stats
    model.train()
    return report


def development_score(report):
    """Use the full four-step holdout and its loaded subset with fixed physical scales."""
    total = 0.
    for group, weight in (("all", .55), ("loaded", .45)):
        for key, limit in PREDICTION_LIMITS[4].items():
            value = report["4"][group][key]
            total += weight * (value["p95"] / limit if value["p95"] is not None and not value["nonfinite"] else 100.)
    return total


class UpdateStep:
    """Capture the same gradient work as eager; the fresh Adam update stays explicit."""

    def __init__(self, model, optimizer, keypoint_weight, backend, clip):
        self.model, self.optimizer = model, optimizer
        self.parameters = tuple(model.parameters())
        self.keypoint_weight, self.backend, self.clip = keypoint_weight, backend, clip
        self.graph = self.input = self.output = self.shape = None

    def compute(self, batch):
        loss, stats = rollout_loss(self.model, batch, keypoint_weight=self.keypoint_weight)
        grads = torch.autograd.grad(loss, self.parameters)
        return stats, grads

    def gradients(self, batch):
        if self.backend == "eager":
            return self.compute(batch)
        signature = tuple((name, value.shape, value.dtype, value.device) for name, value in batch.items())
        if self.shape != signature:
            self.graph = self.output = None
            self.input = {name: value.clone() for name, value in batch.items()}
            device = next(iter(self.input.values())).device
            caller = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(caller)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.compute(self.input)
            caller.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = self.compute(self.input)
            self.shape = signature
        else:
            for name, value in batch.items():
                self.input[name].copy_(value)
        self.graph.replay()
        return self.output

    def apply(self, grads):
        for parameter, gradient in zip(self.parameters, grads, strict=True):
            # Graph replay overwrites every gradient in its original storage before clipping.
            parameter.grad = gradient
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.clip, foreach=True)
        self.optimizer.step()
        return norm

    def __call__(self, batch):
        stats, grads = self.gradients(batch)
        norm = self.apply(grads)
        return stats | {"gradient_norm": norm.detach()}


def make_optimizer(model, lr, device):
    return torch.optim.Adam(model.parameters(), lr=lr, fused=torch.device(device).type == "cuda")


def max_difference(first, second):
    return max(float((a.detach() - b.detach()).abs().amax()) for a, b in zip(first, second, strict=True))


def parity(args, mujoco_model, model, batch):
    """Check outputs, loss, gradients, Adam and post-reload next action on real data."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph validation requires CUDA")
    device = args.device
    eager_model = copy.deepcopy(model)
    graph_model = copy.deepcopy(model)
    eager_opt = make_optimizer(eager_model, args.lr, device)
    graph_opt = make_optimizer(graph_model, args.lr, device)
    eager = UpdateStep(eager_model, eager_opt, args.keypoint_weight, "eager", args.clip)
    graph = UpdateStep(graph_model, graph_opt, args.keypoint_weight, "cuda_graph", args.clip)
    p0 = eager_model(batch["x"][:, 0], batch["u"][:, 0], batch["aux"][:, 0], batch["sim"]).detach()
    p1 = graph_model(batch["x"][:, 0], batch["u"][:, 0], batch["aux"][:, 0], batch["sim"]).detach()
    eager_stats, eager_grads = eager.gradients(batch)
    graph_stats, graph_grads = graph.gradients(batch)
    pairs = [(p0, p1), *zip(eager_stats.values(), graph_stats.values(), strict=True),
             *zip(eager_grads, graph_grads, strict=True)]
    for a, b in pairs:
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-4)
    loss_error = abs(float(eager_stats["wm_loss"]) - float(graph_stats["wm_loss"]))
    gradient_error = max_difference(eager_grads, graph_grads)
    eager.apply(eager_grads)
    graph.apply(graph_grads)
    for a, b in zip(eager_model.parameters(), graph_model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-4)
    step_error = max_difference(eager_model.parameters(), graph_model.parameters())
    temporary = args.output / "graph_roundtrip.pt"
    torch.save({"model": graph_model.state_dict(), "model_config": graph_model.export_config(),
                "optimizer": graph_opt.state_dict()}, temporary)
    loaded_model, restored = load_world_model(temporary, mujoco_model, device)
    loaded_opt = make_optimizer(loaded_model, args.lr, device)
    loaded_opt.load_state_dict(restored["optimizer"])
    changed = dict(batch, mask=batch["mask"].roll(1, 0))
    graph(changed)
    UpdateStep(loaded_model, loaded_opt, args.keypoint_weight, "eager", args.clip)(changed)
    for a, b in zip(loaded_model.parameters(), graph_model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-4)
    reload_error = max_difference(loaded_model.parameters(), graph_model.parameters())
    temporary.unlink()
    result = dict(status="PASS", batch=int(batch["x"].shape[0]), horizon=int(batch["u"].shape[1]),
                  prediction_max_abs=float((p0 - p1).abs().max()), loss_max_abs=loss_error,
                  gradient_max_abs=gradient_error, adam_parameter_max_abs=step_error,
                  checkpoint_reload_next_parameter_max_abs=reload_error, actor_updates=0, critic_updates=0)
    write_json(args.output / "graph_parity.json", result)
    emit(args.output, "graph_parity", **result)


def save_checkpoint(path, model, optimizer, generator, update, summary, identity, *, extra_state=None):
    temporary = path.with_suffix(".pt.tmp")
    checkpoint = dict(model=model.state_dict(), model_config=model.export_config(), optimizer=optimizer.state_dict(),
                      sampler_rng=generator.get_state(), torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state(model.input_mean.device) if model.input_mean.is_cuda else None,
                      numpy_rng=(lambda value: (value[0], value[1].tolist(), *value[2:]))(np.random.get_state()),
                      python_rng=random.getstate(), update=update, summary=summary, identity=identity,
                      actor_updates=0, critic_updates=0, policy_updates=0)
    if extra_state is not None:
        checkpoint["extra_state"] = extra_state
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    write_json(path.with_suffix(".json"), dict(checkpoint_sha256=digest(path), update=update,
                                              summary=summary, identity=identity))
    return path


def train(args):
    device = torch.device(args.device)
    if args.backend == "cuda_graph" and device.type != "cuda":
        raise ValueError("CUDA Graph cannot run on a CPU")
    if (args.updates < 1 or args.batch < 1 or args.eval_interval < 1
            or args.warmup_steps < 0 or not 1 <= args.warmup_horizon <= args.window
            or args.lr <= 0 or args.plateau_patience < 0 or args.short_every < 0
            or (args.short_every and args.short_window >= args.window)
            or not 0 < args.lr_floor <= args.lr or not 0 < args.lr_factor < 1):
        raise ValueError("Invalid training shape or update budget")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision(args.matmul)
    started = perf_counter()
    _, mujoco_model, ref, _ = open_scene(args)
    train_data = ReplayDataset(args.train, "train", device)
    dev = ReplayDataset(args.development, "development", device)
    check_isolation(train_data, dev)
    if ref.sha256 != train_data.receipts[0]["reference_sha256"]:
        raise ValueError("Acquired data do not belong to the selected Cube1 reference")
    generator_device = device if len(train_data.runs) == 1 else torch.device("cpu")
    generator = torch.Generator(device=generator_device).manual_seed(args.seed + 5000)
    model = build_model(mujoco_model, args.variant, args.feature_mode, not args.no_control_error,
                        tuple(args.hidden), d1_velocity=args.d1_velocity).to(device)
    optimizer = make_optimizer(model, args.lr, device)
    codec = StateCodec(model.features.geometry)
    baseline_counters = {"supervised_positions": 0, "drawn_windows": 0, "training_seconds": 0.}
    update = 0
    normal_start = perf_counter()
    if args.resume:
        if digest(args.resume) != read_json(args.resume.with_suffix(".json"))["checkpoint_sha256"]:
            raise ValueError("Resume checkpoint does not match its receipt")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint["model_config"] != model.export_config():
            raise ValueError("Resume model and options have different dynamics contracts")
        if checkpoint["identity"]["train"] != train_data.receipts and not args.continue_with_more_data:
            raise ValueError("Resume replay differs. Extra registered training runs require a data-release change flag.")
        if checkpoint["identity"]["development"] != dev.receipts:
            raise ValueError("Resume must preserve the model selection release")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if args.lr != checkpoint["identity"]["args"]["lr"]:
            raise ValueError("Resume base learning rate differs from the recorded starting rate")
        if checkpoint["identity"]["sampler_device_type"] == generator_device.type:
            generator.set_state(checkpoint["sampler_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        nr = checkpoint["numpy_rng"]
        np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), *nr[2:]))
        random.setstate(checkpoint["python_rng"])
        update = checkpoint["update"]
        baseline_counters = {key: checkpoint["summary"][key] for key in baseline_counters}
        normalization = dict(restored_from=str(args.resume), normalized_transitions=int(model.normalization_count))
        del checkpoint
    else:
        normalization = fit_normalizers(model, train_data.fit_batches(args.norm_samples, 4096, args.seed + 1000))
    if update >= args.updates:
        raise ValueError("Target update must follow the loaded optimizer update")
    synchronize(device)
    identity = dict(
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        train=train_data.receipts, development=dev.receipts, reference_sha256=ref.sha256, seed=args.seed,
        sampler_device_type=generator_device.type, runtime={"torch": str(torch.__version__), "python": platform.python_version(),
                                                           "platform": platform.platform(), "device": str(device),
                                                           "cuda": torch.version.cuda,
                                                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        args={k: str(v) if isinstance(v, Path) else [str(x) if isinstance(x, Path) else x for x in v]
              if isinstance(v, list) else v for k, v in vars(args).items()},
        normalization=normalization, model=model.export_config(), actor_updates=0, critic_updates=0, policy_updates=0,
    )
    write_json(args.output / "config.json", identity)
    emit(args.output, "setup", normalization_s=perf_counter() - normal_start,
         elapsed_s=perf_counter() - started, updates_already_completed=update, devices=identity["runtime"])
    if args.parity:
        sampler_state = generator.get_state()
        batch = train_data.training_batch(args.batch, args.window, generator)
        parity(args, mujoco_model, model, batch)
        generator.set_state(sampler_state)
        if args.parity_only:
            return
    fixed = dev.fixed_windows(args.eval_windows, args.eval_horizon, args.seed + 2000)
    horizons = {args.warmup_horizon, args.window}
    if args.short_every:
        horizons.add(args.short_window)
    execution = {h: UpdateStep(model, optimizer, args.keypoint_weight, args.backend, args.clip) for h in horizons}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_score, best_update = math.inf, None
    plateau_score, plateau_evals = math.inf, 0
    if args.resume:
        plateau = read_json(args.resume.with_suffix(".json"))["summary"].get("plateau", {})
        plateau_score = plateau.get("best_score", math.inf)
        plateau_evals = plateau.get("evals_since_improvement", 0)
    best_path = None
    evaluation_time = fit_time = 0.
    main_updates = update
    valid_positions = baseline_counters["supervised_positions"]
    train_windows = baseline_counters["drawn_windows"]
    keep = set(args.checkpoints) | {args.updates}
    accum, accum_valid = None, None
    accum_updates = 0
    interval_horizons = {}
    interval_started = perf_counter()
    while update < args.updates:
        if update < args.warmup_steps:
            horizon = args.warmup_horizon
        elif args.short_every and (update + 1) % args.short_every == 0:
            horizon = args.short_window
        else:
            horizon = args.window
        batch = train_data.training_batch(args.batch, horizon, generator)
        stats = execution[horizon](batch)
        update += 1
        valid = stats.pop("valid_steps")
        accum_valid = valid.clone() if accum_valid is None else accum_valid + valid
        stacked = torch.stack([value.float() for value in stats.values()])
        accum = stacked if accum is None else accum + stacked
        accum_updates += 1
        interval_horizons[horizon] = interval_horizons.get(horizon, 0) + args.batch
        if update % args.eval_interval and update not in keep and update != args.warmup_steps:
            continue
        synchronize(device)
        duration = perf_counter() - interval_started
        fit_time += duration
        values = dict(zip(stats.keys(), accum.tolist(), strict=True))
        valid_positions += int(accum_valid)
        train_windows += accum_updates * args.batch
        if not all(math.isfinite(v) for v in values.values()):
            emit(args.output, "numerical_failure", update=update, supervised_positions=valid_positions)
            raise RuntimeError("Nonfinite model loss or gradient")
        average = {key: value / accum_updates for key, value in values.items()}
        emit(args.output, "train", update=update, horizon=horizon, interval_updates=accum_updates,
             drawn_windows_by_horizon=interval_horizons,
             training_seconds=baseline_counters["training_seconds"] + fit_time,
             seconds_per_update=duration / accum_updates, lr=optimizer.param_groups[0]["lr"],
             supervised_positions=valid_positions, drawn_windows=train_windows,
             peak_allocated_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
             **average)
        summary = dict(supervised_positions=valid_positions, drawn_windows=train_windows,
                       training_seconds=baseline_counters["training_seconds"] + fit_time)
        if update % args.eval_interval == 0 or update in keep:
            eval_started = perf_counter()
            dev_report = development(model, codec, fixed, args.eval_horizon)
            score = development_score(dev_report)
            summary.update(score=score, development=dev_report)
            synchronize(device)
            evaluation_time += perf_counter() - eval_started
            small = {name: {key: value["p95"] for key, value in row["all"].items()}
                     for name, row in dev_report.items()}
            if score < plateau_score - .005:
                plateau_score, plateau_evals = score, 0
            else:
                plateau_evals += 1
            if args.plateau_patience and plateau_evals >= args.plateau_patience:
                for group in optimizer.param_groups:
                    group["lr"] = max(args.lr_floor, group["lr"] * args.lr_factor)
                emit(args.output, "learning_rate", update=update, learning_rate=optimizer.param_groups[0]["lr"])
                plateau_evals = 0
            summary["plateau"] = {"best_score": plateau_score, "evals_since_improvement": plateau_evals,
                                  "learning_rate": optimizer.param_groups[0]["lr"]}
            group_p95 = {name: {group: {key: row[group][key]["p95"] for key in PREDICTION_LIMITS[4]}
                                for group in row if group != "all"} for name, row in dev_report.items()}
            emit(args.output, "development", update=update, development_score=score, p95=small,
                 P95_by_physical_group=group_p95)
            if score < best_score:
                best_score, best_update = score, update
                best_path = save_checkpoint(args.output / "best.pt", model, optimizer, generator, update, summary, identity)
        if update in keep:
            save_checkpoint(args.output / f"wm_{update:05d}.pt", model, optimizer, generator, update, summary, identity)
        interval_started = perf_counter()
        accum, accum_valid, accum_updates = None, None, 0
        interval_horizons = {}
    result = dict(status="COMPLETE", best_update=best_update, best_score=best_score, best_checkpoint=str(best_path),
                  best_sha256=digest(best_path), updates_this_run=update - main_updates, final_update=update,
                  training_seconds=fit_time, evaluation_seconds=evaluation_time, wall_seconds=perf_counter() - started,
                  cumulative_supervised_positions=valid_positions, cumulative_window_draws=train_windows,
                  actor_updates=0, critic_updates=0, policy_updates=0, train_receipts=train_data.receipts)
    write_json(args.output / "summary.json", result)
    emit(args.output, "complete", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--development", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--variant", choices=["baseline", "d0", "d1"], default="d0")
    parser.add_argument("--feature-mode", choices=["world", "object", "palm"])
    parser.add_argument("--no-control-error", action="store_true")
    parser.add_argument("--d1-velocity", choices=["semi_implicit", "substep"], default="semi_implicit")
    parser.add_argument("--hidden", nargs="+", type=int, default=[2048, 2048, 2048])
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--warmup-horizon", type=int, default=4)
    parser.add_argument("--short-every", type=int, default=0)
    parser.add_argument("--short-window", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--checkpoints", nargs="*", type=int, default=[1000, 3000, 5000, 10000, 20000, 40000, 80000])
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-windows", type=int, default=1024)
    parser.add_argument("--eval-horizon", type=int, choices=[4, 8, 16, 32], default=16)
    parser.add_argument("--norm-samples", type=int, default=196608)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--plateau-patience", type=int, default=0)
    parser.add_argument("--lr-floor", type=float, default=.00001)
    parser.add_argument("--lr-factor", type=float, default=.5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--keypoint-weight", type=float, default=.05)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continue-with-more-data", action="store_true")
    parser.add_argument("--backend", choices=["eager", "cuda_graph"], default="cuda_graph")
    parser.add_argument("--matmul", choices=["highest", "high"], default="highest")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=49)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
