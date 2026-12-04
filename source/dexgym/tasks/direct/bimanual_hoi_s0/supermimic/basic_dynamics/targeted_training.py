"""Train a matched Cube1 D0 fine-tuning arm from a registered physical replay pool."""

import argparse
import copy
import json
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from ..codec import STATE_SLICES, StateCodec, rotation_delta
from ..contact_repair import open_scene
from ..qualification import PREDICTION_LIMITS, _prediction_errors
from .collection import DEFAULT_LIBRARY
from .contact_sampler import ContactReplay
from .dataset import ReplayDataset, check_isolation, digest, read_json
from .paired_dataset import PairedResponseDataset
from .qualification import _cohorts, open_loop
from .response_loss import targeted_rollout_loss
from .train import (UpdateStep, emit, load_world_model, make_optimizer, max_difference,
                    save_checkpoint, synchronize, write_json)

ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
D0_SHA = "a389aec289dfa5c444f88c79b5c3268cc7edb6b8845cb0d3d9886398ef65108b"
MILESTONES = (1000, 3000, 5000)
SELECTION_WEIGHTS = {"ordinary_pose": .40, "stable_right_pose": .15, "onset_angular_error": .15,
                     "pair_left": .10, "pair_right": .10, "pair_coupled": .10}
POSE_KEYS = tuple(PREDICTION_LIMITS[4])
ANGLE_RATE = STATE_SLICES["object_angular_velocity"]
MODES = ("left", "right", "coupled")

def choose_rows(window, mask):
    return {name: value[mask] for name, value in window.items()}

def dev_windows(replay, count, seed):
    """Register the dev cohorts before any optimizer update. Never accept qualification."""
    if replay.split != "development":
        raise ValueError("Only the development split may be used for candidate scoring")
    tape = replay.fixed_windows(count * 4, 8, seed)
    known = tape["current_contact_known"][:, 0] & tape["contact_label_valid"][:, 0]
    right0 = (tape["current_contact_mode"][:, 0] & 2) != 0
    right1 = (tape["end_contact_mode"][:, 0] & 2) != 0
    stable = _cohorts(tape, 4)["start_right"] & _cohorts(tape, 4)["stable_contact"]
    onset = tape["mask"][:, 0] & known & ~right0 & right1
    return {"ordinary": choose_rows(tape, slice(0, count)),
            "stable_right": choose_rows(tape, stable.nonzero().flatten()[:count]),
            "onset": choose_rows(tape, onset.nonzero().flatten()[:count])}

def pose_metrics(codec, tape, predict, horizon):
    step = horizon - 1
    valid = tape["mask"][:, step]
    if not valid.any():
        return {"n": 0, "episodes": 0, "p95": None}
    target = tape["x1"][valid, step]
    estimate = predict[valid, step]
    if not torch.isfinite(estimate).all():
        raise FloatingPointError("Nonfinite development predictions")
    e = _prediction_errors(codec, estimate, target, codec.decode(target))
    return {"n": len(target), "episodes": int(tape["episode_id"][valid, step].unique().numel()),
            "p95": {key: float(e[key].quantile(.95)) for key in POSE_KEYS}}

def onset_metrics(tape, predict):
    if not len(predict):
        return {"n": 0}
    reference = tape["x1"][:, 0, ANGLE_RATE]
    old = tape["x"][:, 0, ANGLE_RATE]
    forecast = predict[:, 0, ANGLE_RATE]
    return dict(n=len(reference), episodes=int(tape["episode_id"][:, 0].unique().numel()),
                measured_change_median=float((reference - old).norm(dim=-1).median()),
                predicted_change_median=float((forecast - old).norm(dim=-1).median()),
                angular_error_p95=float((forecast - reference).norm(dim=-1).quantile(.95)),
                pose_error_p95=float(rotation_delta(
                    tape["x1"][:, 0, STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3)),
                    predict[:, 0, STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3))
                ).norm(dim=-1).rad2deg().quantile(.95)))

def pair_prediction(model, data, *, batch_size=256):
    """Use both executed tapes from the identical visible starting state."""
    n, horizon, _, _ = data["u"].shape
    def both(value):
        return value.repeat_interleave(2, dim=0)
    tape = dict(x=both(data["x"]), aux=both(data["aux"]), sim=both(data["sim"]),
                u=data["u"].transpose(1, 2).reshape(n * 2, horizon, 64),
                mask=both(data["mask"]))
    result = open_loop(model, tape, batch_size=batch_size)
    return result.unflatten(0, (n, 2)).transpose(1, 2)

def response_vectors(value):
    plus, minus = value.unbind(-2)
    p = STATE_SLICES["object_position"]
    r = STATE_SLICES["object_rotation"]
    return (plus[..., p] - minus[..., p],
            rotation_delta(minus[..., r].unflatten(-1, (3, 3)),
                           plus[..., r].unflatten(-1, (3, 3))),
            plus[..., ANGLE_RATE] - minus[..., ANGLE_RATE])

def response_stats(predicted, actual, mask):
    if not mask.any():
        return {"n": 0}
    p, a = predicted[mask], actual[mask]
    if not torch.isfinite(p).all():
        raise FloatingPointError("Nonfinite development pair responses")
    axis = a.abs().argmax(-1, keepdim=True)
    direction = (p.gather(-1, axis).sign() == a.gather(-1, axis).sign()).float()
    cosine = torch.nn.functional.cosine_similarity(p, a)
    scale = p.norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)
    return dict(n=len(a), direction=float(direction.mean()), cosine=float(cosine.quantile(.5)),
                magnitude_ratio=float(scale.quantile(.5)))

def pair_metrics(data, pred):
    """Issued-tape finite responses, with smooth and switching conditions kept distinct."""
    if data is None:
        return {}
    if "expected_hand" not in data:
        raise ValueError("A development pair must keep its physical action group")
    left, right = data["expected_hand"].bool().unbind(-1)
    groups = dict(left=left & ~right, right=right & ~left, coupled=left & right)
    estimate, actual = response_vectors(pred), response_vectors(data["x1"])
    report = {}
    for horizon in (1, 2, 4, 8):
        if horizon > pred.shape[1]:
            break
        t = horizon - 1
        base = data["mask"][:, t] & data["excited"][:, t]
        report[str(horizon)] = {
            name: {label: {
                physical: response_stats(m[:, t], y[:, t], base & mode & group & data["strong"][:, t, c])
                for physical, c, m, y in zip(("position", "rotation", "angular_velocity"), (0, 1, 3),
                                              estimate, actual, strict=True)
            } for label, mode in (("smooth", data["smooth"][:, t]), ("switch", data["switch"][:, t]))}
            for name, group in groups.items()
        }
    return report

def selection_terms(dev):
    limits = PREDICTION_LIMITS[4]
    def pose(row):
        return None if row["p95"] is None else sum(row["p95"][k] / limits[k] for k in POSE_KEYS) / len(POSE_KEYS)
    terms = dict(ordinary_pose=pose(dev["pose"]["ordinary"]["4"]),
                 stable_right_pose=pose(dev["pose"]["stable_right"]["4"]),
                 onset_angular_error=dev["onset"].get("angular_error_p95"))
    if terms["onset_angular_error"] is not None:
        terms["onset_angular_error"] /= 5.
    for hand in MODES:
        group = dev["pair"].get("4", {}).get(hand, {})
        rows = [stats for label in group.values() for key, stats in label.items()
                if key in ("position", "rotation") and stats["n"] >= 8]
        terms[f"pair_{hand}"] = None
        if rows:
            terms[f"pair_{hand}"] = sum((1. - s["direction"]) + .5 * (1. - s["cosine"])
                                       + .5 * abs(1. - s["magnitude_ratio"]) for s in rows) / len(rows)
    return terms

@torch.no_grad()
def evaluate_development(model, codec, windows, pair):
    model.eval()
    results = {"pose": {}}
    for name, tape in windows.items():
        if tape["u"].shape[0]:
            y = open_loop(model, tape, batch_size=256)
        else:
            y = torch.empty_like(tape["x1"])
        if name == "onset":
            results["onset"] = onset_metrics(tape, y)
        else:
            results["pose"][name] = {str(h): pose_metrics(codec, tape, y, h) for h in (1, 2, 4, 8)}
    results["pair"] = {} if pair is None else pair_metrics(pair, pair_prediction(model, pair))
    terms = selection_terms(results)
    used = {k: SELECTION_WEIGHTS[k] for k, value in terms.items() if value is not None}
    results["selection"] = dict(terms=terms, weighted_score=sum(w * terms[k] for k, w in used.items()) / sum(used.values()),
                                effective_weights={k: w / sum(used.values()) for k, w in used.items()})
    model.train()
    return results

class TargetedStep(UpdateStep):
    def __init__(self, model, optimizer, args, weight, backend=None):
        super().__init__(model, optimizer, args.keypoint_weight, backend or args.backend, args.clip)
        self.weight = weight

    def compute(self, batch):
        pair = {key.removeprefix("pair_"): value for key, value in batch.items() if key.startswith("pair_")}
        ordinary = {key: batch[key] for key in ("x", "x1", "u", "aux", "sim", "mask")}
        loss, stats = targeted_rollout_loss(self.model, ordinary, pair, keypoint_weight=self.keypoint_weight,
                                           response_weight=self.weight)
        return stats, torch.autograd.grad(loss, self.parameters)

def combine(ordinary, pair):
    fields = ("x", "aux", "sim", "u", "x1", "mask", "smooth", "switch", "excited", "strong")
    return {k: ordinary[k] for k in ("x", "x1", "u", "aux", "sim", "mask")} | {
        "pair_" + name: pair[name] for name in fields}

def assert_match(a, b):
    torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-4)

def check_parity(args, scene, initial, batch, alternate, weight):
    """Exercise an actual batch through the pair loss, captured backward, Adam and resume."""
    eager_model, graph_model = copy.deepcopy(initial), copy.deepcopy(initial)
    eager_opt = make_optimizer(eager_model, args.lr, args.device)
    graph_opt = make_optimizer(graph_model, args.lr, args.device)
    eager = TargetedStep(eager_model, eager_opt, args, weight, "eager")
    graph = TargetedStep(graph_model, graph_opt, args, weight, "cuda_graph")
    e_prediction = eager_model(batch["x"][:, 0], batch["u"][:, 0], batch["aux"][:, 0], batch["sim"]).detach()
    g_prediction = graph_model(batch["x"][:, 0], batch["u"][:, 0], batch["aux"][:, 0], batch["sim"]).detach()
    assert_match(e_prediction, g_prediction)
    e_stats, e_grads = eager.gradients(batch)
    g_stats, g_grads = graph.gradients(batch)
    for key in e_stats:
        assert_match(e_stats[key], g_stats[key])
    for x, y in zip(e_grads, g_grads, strict=True):
        assert_match(x, y)
    grad_err = max_difference(e_grads, g_grads)
    loss_err = abs(float(e_stats["wm_loss"] - g_stats["wm_loss"]))
    eager.apply(e_grads)
    graph.apply(g_grads)
    for x, y in zip(eager_model.parameters(), graph_model.parameters(), strict=True):
        assert_match(x, y)
    adam_err = max_difference(eager_model.parameters(), graph_model.parameters())
    filename = args.output / "parity_roundtrip.pt"
    torch.save(dict(model=graph_model.state_dict(), model_config=graph_model.export_config(),
                    optimizer=graph_opt.state_dict()), filename)
    loaded, data = load_world_model(filename, scene, args.device)
    resumed_opt = make_optimizer(loaded, args.lr, args.device)
    resumed_opt.load_state_dict(data["optimizer"])
    graph(alternate)
    TargetedStep(loaded, resumed_opt, args, weight, "eager")(alternate)
    for x, y in zip(loaded.parameters(), graph_model.parameters(), strict=True):
        assert_match(x, y)
    filename.unlink()
    return dict(status="PASS", forward_error=float((e_prediction - g_prediction).abs().max()),
                loss_error=loss_err, gradient_error=grad_err, adam_error=adam_err,
                reload_error=max_difference(loaded.parameters(), graph_model.parameters()),
                state_windows=int(batch["x"].shape[0]), pair_windows=int(batch["pair_x"].shape[0]),
                state_horizon=int(batch["x"].shape[1]), pair_horizon=int(batch["pair_u"].shape[1]))

def counters_at_start():
    return dict(ordinary_valid_steps=0, pair_valid_steps=0, pair_smooth_responses=0, pair_switch_responses=0)

def run(args):
    start_time = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    if digest(args.initial) != D0_SHA:
        raise ValueError("Targeted arms must begin at the frozen Cube1 D0-14k weights")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision(args.matmul)
    device = torch.device(args.device)
    if device.type != "cuda" and (args.parity_only or args.backend == "cuda_graph"):
        raise ValueError("Graph execution requires CUDA")
    _, scene, reference, _ = open_scene(args)
    model, base_checkpoint = load_world_model(args.initial, scene, device)
    base_config = base_checkpoint["model_config"]
    if (base_checkpoint["update"] != 14000 or base_config["variant"] != "d0" or base_config["input_dim"] != 370
            or base_config["hidden"] != [2048] * 3 or base_config["output_dim"] != 92):
        raise ValueError("Unexpected frozen D0 contract")
    del base_checkpoint
    optimizer = make_optimizer(model, args.lr, device)
    codec = StateCodec(model.features.geometry)
    training = ReplayDataset(args.train, "train", device)
    dev = ReplayDataset(args.development, "development", device)
    check_isolation(training, dev)
    manifest = read_json(args.manifest)
    if reference.sha256 != training.receipts[0]["reference_sha256"] or digest(args.manifest) != training.receipts[0]["split_manifest_sha256"]:
        raise ValueError("Selected scene and split must match the sealed physical data")
    balanced, response = ARMS[args.arm]
    replay = ContactReplay(training, balanced=balanced, repetition_cap=args.repetition_cap)
    pairs = PairedResponseDataset(args.pair_train, manifest=manifest, sim=training.runs[0].sim[0],
                                  device=device, seed=args.seed + 8101, split="train")
    dev_pairs = PairedResponseDataset(args.pair_development, manifest=manifest, sim=dev.runs[0].sim[0],
                                      device=device, seed=args.seed + 8102, split="development")
    generator = torch.Generator().manual_seed(args.seed + 5101)
    weight = args.pair_weight if response else 0.
    identity = dict(code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    train=training.receipts, development=dev.receipts, reference_sha256=reference.sha256,
                    split_manifest_sha256=digest(args.manifest), initial_sha256=D0_SHA, initial_update=14000,
                    actor_updates=0, critic_updates=0, policy_updates=0, arm=args.arm, balanced=balanced,
                    response_weight=weight, normalization="D0-14k frozen", pair_train=pairs.receipts,
                    pair_development=dev_pairs.receipts, seed=args.seed,
                    learning_rate=args.lr, optimizer="fresh Adam", clip=args.clip, matmul=args.matmul,
                    batch=args.batch, pair_batch=args.pair_batch, window_schedule=[8, 8, 8, 4], pair_horizons=[1, 2, 4],
                    keypoint_weight=args.keypoint_weight, repetition_cap=args.repetition_cap, dev_windows=args.dev_windows,
                    backend=args.backend, device=str(device), python=platform.python_version(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    selection_weights=SELECTION_WEIGHTS, max_ordinary_regression=.10)
    write_json(args.output / "config.json", identity)
    counters = counters_at_start()
    update = 0
    fit_seconds, evaluation_seconds, best = 0., 0., None
    if args.resume:
        meta = read_json(args.resume.with_suffix(".json"))
        if digest(args.resume) != meta["checkpoint_sha256"]:
            raise ValueError("Resume checkpoint receipt mismatch")
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("A resumed factorial arm must preserve its exact experimental contract")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler_rng"])
        replay.load_state_dict(state["extra_state"]["ordinary"])
        pairs.load_state_dict(state["extra_state"]["pairs"])
        counters = state["summary"]["cumulative_counts"]
        update = state["update"]
        fit_seconds = state["summary"]["training_seconds"]
        evaluation_seconds = state["summary"]["evaluation_seconds"]
        previous = state["extra_state"].get("best")
        if previous:
            best = (tuple(previous["ranking"]), Path(previous["checkpoint"]))
        del state
    if args.updates <= update:
        raise ValueError("Additional update limit does not exceed the restored update")
    if args.parity_only:
        for h in (4, 8):
            sample = lambda: combine(replay.training_batch(args.batch, h, generator), pairs.sample(args.pair_batch, 4))
            result = check_parity(args, scene, model, sample(), sample(), weight)
            write_json(args.output / f"graph_parity_h{h}.json", result)
            emit(args.output, "graph_parity", **result)
        return
    windows = dev_windows(dev, args.dev_windows, args.seed + 6301)
    frozen_dev_pairs = dev_pairs.all(8)
    # The baseline is always the frozen initialization, including during checkpoint resume.
    if update:
        init, _ = load_world_model(args.initial, scene, device)
        baseline = evaluate_development(init, codec, windows, frozen_dev_pairs)
        del init
    else:
        baseline = evaluate_development(model, codec, windows, frozen_dev_pairs)
    write_json(args.output / "development_baseline.json", baseline)
    steps = {h: TargetedStep(model, optimizer, args, weight) for h in (4, 8)}
    keep = set(MILESTONES) | {args.updates}
    interval_start = update
    interval_begin = perf_counter()
    stats_sum = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while update < args.updates:
        horizon = 4 if (update + 1) % 4 == 0 else 8
        batch = combine(replay.training_batch(args.batch, horizon, generator), pairs.sample(args.pair_batch, 4))
        result = steps[horizon](batch)
        values = torch.stack([t.float() for t in result.values()])
        stats_sum = values if stats_sum is None else stats_sum + values
        update += 1
        if update % args.log_interval and update not in keep:
            continue
        synchronize(device)
        elapsed = perf_counter() - interval_begin
        fit_seconds += elapsed
        elapsed_updates = update - interval_start
        totals = dict(zip(result.keys(), stats_sum.tolist(), strict=True))
        if not all(np.isfinite(v) for v in totals.values()):
            raise FloatingPointError("Nonfinite training loss or gradient")
        for key in counters:
            counters[key] += int(totals[key])
        emit(args.output, "train", update=update, interval_updates=elapsed_updates, fit_seconds=fit_seconds,
             seconds_per_update=elapsed / elapsed_updates, cumulative_counts=counters.copy(),
             peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
             averages={k: v / elapsed_updates for k, v in totals.items()})
        if update in keep:
            started_eval = perf_counter()
            report = evaluate_development(model, codec, windows, frozen_dev_pairs)
            evaluation_seconds += perf_counter() - started_eval
            ordinary = report["pose"]["ordinary"]["4"]["p95"]
            initial = baseline["pose"]["ordinary"]["4"]["p95"]
            worst = max(ordinary[key] / initial[key] - 1. for key in POSE_KEYS)
            score = report["selection"]["weighted_score"]
            admissible = worst <= identity["max_ordinary_regression"]
            ranking = (not admissible, score, update)
            summary = dict(cumulative_counts=counters.copy(), training_seconds=fit_seconds,
                           evaluation_seconds=evaluation_seconds, development=report,
                           worst_ordinary_relative_change=worst, eligible_ordinary=admissible)
            filename = args.output / f"wm_{update:05d}.pt"
            if best is None or ranking < best[0]:
                best = (ranking, filename)
            save_checkpoint(filename, model, optimizer, generator, update, summary, identity,
                            extra_state=dict(ordinary=replay.state_dict(), pairs=pairs.state_dict(),
                                             best=dict(ranking=list(best[0]), checkpoint=str(best[1]))))
            write_json(args.output / f"sampling_{update:05d}.json",
                       dict(ordinary=replay.report(), paired=pairs.draw_report()))
            emit(args.output, "development", update=update, score=score, eligible_ordinary=admissible,
                 worst_ordinary_relative_change=worst, selection=report["selection"],
                 ordinary_h4_p95=ordinary, onset=report["onset"], checkpoint=str(filename))
        stats_sum = None
        interval_start = update
        interval_begin = perf_counter()
    summary = dict(status="COMPLETE", arm=args.arm, additional_updates=update, initial_update=14000,
                   actor_updates=0, critic_updates=0, policy_updates=0, fit_seconds=fit_seconds,
                   evaluation_seconds=evaluation_seconds, wall_seconds=perf_counter() - start_time,
                   cumulative_counts=counters, best_checkpoint=str(best[1]), best_sha256=digest(best[1]),
                   best_development_score=best[0][1], ordinary_admissible=not best[0][0])
    write_json(args.output / "summary.json", summary)
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("train", "development", "pair-train", "pair-development"):
        parser.add_argument("--" + option, required=True, nargs="+", type=Path)
    for option in ("initial", "manifest", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("eager", "cuda_graph"), default="cuda_graph")
    parser.add_argument("--matmul", choices=("highest", "high"), default="high")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--pair-batch", type=int, default=64)
    parser.add_argument("--dev-windows", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=.00005)
    parser.add_argument("--clip", type=float, default=1.)
    parser.add_argument("--keypoint-weight", type=float, default=.05)
    parser.add_argument("--pair-weight", type=float, default=.1)
    parser.add_argument("--repetition-cap", type=int, default=24)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.pair_batch, args.dev_windows, args.updates, args.log_interval, args.repetition_cap) < 1:
        parser.error("Training, evaluation and logging budgets must be positive")
    if min(args.lr, args.clip, args.pair_weight) <= 0.:
        parser.error("Fine-tuning hyperparameters must be positive")
    result = run(args)
    if result is not None:
        print(json.dumps(result, allow_nan=False), flush=True)

if __name__ == "__main__":
    main()
