"""Audit visible reset and window diversity in the two focused Cube1 releases."""

import argparse
import json
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.contact_sampler import (
    STRATA,
    chronological_strata,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.dataset import PhysicalRun


GRID = 1e-4


def fingerprints(fields, grid=None):
    """Compare complete numeric rows using exact bytes or a fixed encoded-unit grid."""
    width = sum(int(np.prod(field.shape[1:])) for field in fields)
    count = len(fields[0])
    packed = np.empty((count, width), dtype=np.int32)
    column = 0
    for field in fields:
        dim = int(np.prod(field.shape[1:]))
        c = field.reshape(count, dim)
        if np.issubdtype(c.dtype, np.floating):
            if not np.isfinite(c).all():
                raise ValueError("Nonfinite dynamics record in sealed visible-state audit")
            values = c.astype(np.float32, copy=False)
            encoded = values.view(np.int32) if grid is None else np.rint(values / grid).astype(np.int32)
        else:
            encoded = c.astype(np.int32, copy=False)
        packed[:, column:column + dim] = encoded
        column += dim
    return packed.view(np.dtype((np.void, packed.dtype.itemsize * width))).reshape(-1)


def record_base(data, sim, tick, lane, frame):
    cursor = data["cursor"][tick, lane]
    location = np.stack((frame, cursor), axis=-1)
    return [location, data["x"][tick, lane], data["aux"][tick, lane], sim[lane]]


def examine(replay):
    run = PhysicalRun(replay, "train", "cpu")
    meta = run.meta
    registration = meta["focused_rsi_registration"]
    if registration["behavior"] != "frozen_random_actor" or meta["fractions"] != [0, 0, 0, 0, 0, 1]:
        raise ValueError("The focused diversity audit requires its sealed frozen controller")
    d = {key: value.numpy() for key, value in run.data.items()}
    sim = run.sim.numpy()
    episode = d["episode_id"]
    changes = np.concatenate((np.ones_like(episode[:1], dtype=bool), episode[1:] != episode[:-1]))
    if not np.array_equal(changes[1:], d["done"][:-1]):
        raise ValueError("Corrupt chronological episode boundaries")
    origin_tick = np.maximum.accumulate(np.where(changes, np.arange(len(episode))[:, None], 0), axis=0)
    tick, lane = np.nonzero(changes)
    frame = d["cursor"][tick, lane]
    if not np.isin(frame, registration["frames"]).all() or len(np.unique(episode[tick, lane])) != len(frame):
        raise ValueError("Unregistered reset frame or repeated run episode identifier")
    if not d["valid"][tick, lane].all():
        raise ValueError("Focused reset rows must be valid for this audit")
    records = {"reset": (frame, record_base(d, sim, tick, lane, frame))}
    for h in (4, 8):
        strata = chronological_strata(run.data, h).numpy()
        tick, lane = np.nonzero(strata == STRATA.index("right_stable"))
        source = d["cursor"][origin_tick[tick, lane], lane]
        rows = record_base(d, sim, tick, lane, source)
        actual_u = d["u"][tick[:, None] + np.arange(h), lane[:, None]]
        final_x = d["x1"][tick + h - 1, lane]
        records[str(h)] = (source, rows, actual_u, final_x, episode[tick, lane])
    return dict(path=str(replay), manifest_sha256=run.manifest_sha256, run_id=meta["run_id"],
                registration_sha256=registration["sha256"], controller_seed=meta["random_actor_seed"],
                recorded_initial_frames=sorted(set(frame.tolist())), _records=records)


def _unique(keys):
    pooled = [fingerprints(*key) for key in keys]
    combined = np.concatenate(pooled)
    return len(np.unique(combined)), [len(np.unique(p)) for p in pooled]


def counts(releases):
    result = {}
    for h in ("reset", "4", "8"):
        groups = [row["_records"][h] for row in releases]
        base = [row[1] for row in groups]
        exact, exact_runs = _unique([(row, None) for row in base])
        rounded, rounded_runs = _unique([(row, GRID) for row in base])
        total = dict(rows=sum(len(g[0]) for g in groups), exact_visible_starts=exact, grid_visible_starts=rounded)
        per_run = [dict(run_id=r["run_id"], rows=len(g[0]), exact_visible_starts=e, grid_visible_starts=q)
                   for r, g, e, q in zip(releases, groups, exact_runs, rounded_runs, strict=True)]
        if h != "reset":
            nphase, phase_runs = _unique([([row[0]], None) for row in base])
            grid_inputs, input_runs = _unique([(b + [g[2]], GRID) for b, g in zip(base, groups, strict=True)])
            grid_outcomes, outcome_runs = _unique(
                [(b + [g[2], g[3]], GRID) for b, g in zip(base, groups, strict=True)])
            source_episodes = [len(np.unique(g[4])) for g in groups]
            total.update(reset_frame_start_cursor_pairs=nphase, grid_visible_inputs_and_commands=grid_inputs,
                         grid_visible_inputs_commands_and_outcomes=grid_outcomes,
                         distinct_solver_episode_ids=sum(source_episodes))
            for row, n, p, i, o in zip(per_run, source_episodes, phase_runs, input_runs, outcome_runs, strict=True):
                row.update(distinct_solver_episode_ids=n, reset_frame_start_cursor_pairs=p,
                           grid_visible_inputs_and_commands=i, grid_visible_inputs_commands_and_outcomes=o)
        result[h] = dict(combined=total, releases=per_run)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    releases = [examine(path) for path in args.replay]
    for key in ("registration_sha256", "controller_seed"):
        if len({row[key] for row in releases}) != 1:
            raise ValueError(f"Focused releases differ in frozen {key}")
    if len({row["run_id"] for row in releases}) != len(releases):
        raise ValueError("Focused releases repeat their episode namespace")
    result = dict(
        grid_encoded_units=GRID,
        definition="Visible starts contain reset frame, start cursor, x, previous wrist command, and physics context. "
                   "Window input fingerprints also contain actual issued command endpoints across that horizon. "
                   "Fingerprints omit solver cache and are diversity diagnostics, not independence counts.",
        groups=counts(releases),
        releases=[{k: v for k, v in row.items() if k != "_records"} for row in releases],
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["groups"], flush=True)


if __name__ == "__main__":
    main()
