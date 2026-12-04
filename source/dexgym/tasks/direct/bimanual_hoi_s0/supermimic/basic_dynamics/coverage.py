"""Read sealed physical Replay on CPU and count acquisition and contact coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .collection import BEHAVIORS, DISTRIBUTIONS, EVENTS, SPLITS, episode_prefix, write_json
from .dataset import HORIZONS, digest


MODES = ("none", "left", "right", "both")
SOURCE_MODES = (*MODES, "unknown")
FAILURES = ("numerical_failure", "overflow", "task_failure", "command_infeasible", "split_boundary", "dropped")
HISTORY_EVENTS = ("establishment", "release", "recontact")
EXCITATION = ("left_finger_rms_rad", "right_finger_rms_rad", "left_wrist_translation_m",
              "right_wrist_translation_m", "left_wrist_rotation_rad", "right_wrist_rotation_rad")
EXCITATION_THRESHOLDS = (1e-3, 1e-3, 1e-4, 1e-4, 1e-3, 1e-3)


def histogram(labels, keep, size):
    indices = labels[keep]
    if indices.size and (indices.min() < 0 or indices.max() >= size):
        raise ValueError("Unregistered categorical label in physical Replay")
    return np.bincount(indices.astype(np.int64, copy=False), minlength=size)


def named(keys, values):
    return {k: int(v) for k, v in zip(keys, values, strict=True)}


def counted_cursors(values):
    unique, counts = np.unique(values, return_counts=True)
    return {int(v): int(c) for v, c in zip(unique, counts)}


class Counts:
    def __init__(self):
        b, m, e = len(BEHAVIORS), len(MODES), len(EVENTS)
        self.number = Counter()
        self.fail = Counter()
        self.window = Counter()
        self.starts = [Counter() for _ in BEHAVIORS]
        self.arrays = {
            "valid": np.zeros((b,m), dtype=np.int64), "events": np.zeros((b,m,e), dtype=np.int64),
            "event_denominator": np.zeros((b,m,e), dtype=np.int64),
            "source_end": np.zeros((b,5,5), dtype=np.int64), "episode_start_interval": np.zeros((b,m), dtype=np.int64),
            "episode_start_source": np.zeros((b,5), dtype=np.int64), "start_behavior": np.zeros(b, dtype=np.int64),
            "distribution": np.zeros(len(DISTRIBUTIONS), dtype=np.int64),
            "excitation_n": np.zeros((b,m,6), dtype=np.int64), "excitation_sum": np.zeros((b,m,6)),
            "excitation_active": np.zeros((b,m,6), dtype=np.int64),
            "excitation_sides": np.zeros((b,m,4), dtype=np.int64),
            "load_n": np.zeros((b,m,2), dtype=np.int64), "load_sum": np.zeros((b,m,2))}
        self.load_peak = np.zeros((b,m,2))

    def add(self, other):
        for k in self.arrays:
            self.arrays[k] += other.arrays[k]
        self.load_peak = np.maximum(self.load_peak, other.load_peak)
        self.number.update(other.number)
        self.fail.update(other.fail)
        self.window.update(other.window)
        for a, b in zip(self.starts, other.starts):
            a.update(b)

    def report(self):
        a = self.arrays
        table = {}
        for b, behavior in enumerate(BEHAVIORS):
            table[behavior] = {}
            for m, mode in enumerate(MODES):
                cmd = {}
                for j, metric in enumerate(EXCITATION):
                    n = int(a["excitation_n"][b,m,j])
                    cmd[metric] = dict(n=n, mean=float(a["excitation_sum"][b,m,j]/n) if n else None,
                                       above_threshold=int(a["excitation_active"][b,m,j]))
                load = {}
                for j, side in enumerate(("left","right")):
                    n = int(a["load_n"][b,m,j])
                    load[side] = dict(n=n, mean=float(a["load_sum"][b,m,j]/n) if n else None,
                                      maximum=float(self.load_peak[b,m,j]) if n else None)
                table[behavior][mode] = dict(valid_controls=int(a["valid"][b,m]),
                    events=named(EVENTS,a["events"][b,m]), event_denominators=named(EVENTS,a["event_denominator"][b,m]),
                    issued_command_excitation=cmd, active_command_sides=named(MODES,a["excitation_sides"][b,m]),
                    interval_peak_normal_force_N=load)
        attempts = self.number["attempted_controls"]
        return dict(accounting=dict(self.number), distinct_full_windows={str(h): self.window[h] for h in HORIZONS},
            valid_controls_by_behavior=named(BEHAVIORS,a["valid"].sum(1)),
            valid_controls_by_distribution=named(DISTRIBUTIONS,a["distribution"]),
            valid_controls_by_interval_mode=named(MODES,a["valid"].sum(0)),
            events=named(EVENTS,a["events"].sum((0,1))), event_denominators=named(EVENTS,a["event_denominator"].sum((0,1))),
            failure_and_boundary_counts={k:self.fail[k] for k in FAILURES},
            failure_and_boundary_rates_per_attempt={k:self.fail[k]/attempts if attempts else None for k in FAILURES},
            physical_episode_starts={name:dict(attempted=int(a["start_behavior"][b]),
                    cursor_histogram=dict(sorted(self.starts[b].items())),
                    first_valid_interval_mode=named(MODES,a["episode_start_interval"][b]),
                    source_mode_on_valid_first_transition=named(SOURCE_MODES,a["episode_start_source"][b]))
                for b,name in enumerate(BEHAVIORS)},
            valid_source_to_end_controls={name:{src:named(SOURCE_MODES,a["source_end"][b,j]) for j,src in enumerate(SOURCE_MODES)}
                for b,name in enumerate(BEHAVIORS)}, behavior_by_interval_mode=table)


def command_summary(stats, data, group, valid, linked_valid, previous_fingers):
    """Same-episode issued finger changes and actual issued wrist change from causal history."""
    a = stats.arrays
    u, aux = data["u"], data["aux"]
    fingers = u[..., :40]
    prev = np.empty_like(fingers)
    prev[0] = fingers[0] if previous_fingers is None else previous_fingers
    prev[1:] = fingers[:-1]
    dq = (fingers-prev).reshape(*valid.shape,2,20)
    q = np.sqrt(np.mean(np.square(dq), axis=-1))
    dp = (u[...,40:46]-aux[...,:6]).reshape(*valid.shape,2,3)
    p = np.linalg.norm(dp, axis=-1)
    dr = (u[...,46:64]-aux[...,6:24]).reshape(*valid.shape,2,9)
    # Frobenius distance of two rotation matrices is 2 sqrt(2) sin(theta/2).
    angle = 2*np.arcsin(np.clip(np.linalg.norm(dr,axis=-1)/np.sqrt(8.), 0., 1.))
    values = np.concatenate((q,p,angle),axis=-1)
    active = values > EXCITATION_THRESHOLDS
    groups = len(BEHAVIORS)*len(MODES)
    for k in range(6):
        keep = linked_valid if k < 2 else valid
        if not np.isfinite(values[...,k][keep]).all():
            raise ValueError("Nonfinite issued-command differences on valid physical intervals")
        bins = group[keep]
        shape = (len(BEHAVIORS), len(MODES))
        a["excitation_n"][...,k] += histogram(group,keep,groups).reshape(shape)
        a["excitation_sum"][...,k] += np.bincount(bins, weights=values[...,k][keep], minlength=groups).reshape(shape)
        a["excitation_active"][...,k] += histogram(group,keep & active[...,k],groups).reshape(shape)
    sides = active.reshape(*valid.shape,3,2).any(axis=-2)
    side_code = sides[...,0].astype(np.int64) + 2*sides[...,1]
    a["excitation_sides"] += histogram(group*4+side_code, linked_valid, groups*4).reshape(a["excitation_sides"].shape)
    return fingers[-1].copy()


def observe(stats, data, prior, run_prefix, ranges):
    a = stats.arrays
    valid, done, ids, cursor = (data[k] for k in ("valid","done","episode_id","cursor"))
    if valid.dtype != np.bool_ or done.dtype != np.bool_ or ids.dtype != np.int64:
        raise ValueError("Physical validity, termination and episode identifiers have wrong dtypes")
    t, lanes = valid.shape
    if not np.logical_or.reduce([(cursor>=lo)&(cursor+1<hi) for lo,hi in ranges]).all():
        raise ValueError("A source or successor escapes its registered reference block")
    if "next_cursor" in data and not np.array_equal(data["next_cursor"],cursor+1):
        raise ValueError("Cursor and successor do not describe one control interval")
    behavior = data["behavior"].astype(np.int64)
    mode = data["contact_mode"].astype(np.int64)
    group = behavior*len(MODES)+mode
    valid_any = np.ones_like(valid)
    histogram(behavior,valid_any,len(BEHAVIORS))
    histogram(mode,valid,len(MODES))
    new = np.empty_like(valid)
    new[0] = True if prior is None else prior["done"]
    new[1:] = done[:-1]
    if prior is None:
        if not np.array_equal(ids[0],run_prefix+np.arange(lanes)):
            raise ValueError("Physical lane identifiers do not begin in the registered run namespace")
    else:
        if not np.array_equal(ids[0],prior["ids"]+lanes*new[0]):
            raise ValueError("Episode continuity disagrees across shard boundary")
        if ((~new[0]) & ((behavior[0]!=prior["behavior"]) | (cursor[0]!=prior["cursor"]+1))).any():
            raise ValueError("Source behavior or cursor jumped across the shard boundary")
    if not np.array_equal(ids[1:]-ids[:-1],lanes*new[1:]):
        raise ValueError("Physical reset count and row episode identity disagree")
    if ((~new[1:]) & ((behavior[1:]!=behavior[:-1]) | (cursor[1:]!=cursor[:-1]+1))).any():
        raise ValueError("Source behavior or cursor jumped inside an episode")
    if (ids-run_prefix >= 2**42).any():
        raise ValueError("Physical episode lineage exceeds its assigned namespace")
    n = stats.number
    n["attempted_controls"] += valid.size
    n["completed_controls"] += int((data["physical_substeps"]==10).sum())
    n["solver_substeps"] += int(data["physical_substeps"].sum(dtype=np.int64))
    n["valid_transitions"] += int(valid.sum())
    n["invalid_transitions"] += int((~valid).sum())
    n["terminal_valid_transitions"] += int((valid&done).sum())
    n["observed_done_controls"] += int(done.sum())
    n["unique_observed_episodes"] += int(new.sum())
    for k in FAILURES:
        stats.fail[k] += int(data[k].sum())
    a["distribution"] += histogram(data["distribution"],valid,len(DISTRIBUTIONS))
    a["valid"] += histogram(group,valid,a["valid"].size).reshape(a["valid"].shape)
    good = valid & data["contact_label_valid"]
    known = data["current_contact_known"]
    if (new & known).any():
        raise ValueError("An RSI source row claims a known preceding solver contact")
    source = np.where(known,data["current_contact_mode"],4)
    end = np.where(good,data["end_contact_mode"],4)
    histogram(source,valid,5)
    histogram(end,valid,5)
    n["valid_endpoint_contact_labels"] += int(good.sum())
    n["valid_known_source_contact_labels"] += int((valid & known).sum())
    n["valid_measured_source_and_endpoint"] += int((good & known).sum())
    a["source_end"] += histogram(25*behavior+5*source+end,valid,a["source_end"].size).reshape(a["source_end"].shape)
    a["start_behavior"] += histogram(behavior,new,len(BEHAVIORS))
    a["episode_start_interval"] += histogram(group,new & valid,a["valid"].size).reshape(a["valid"].shape)
    a["episode_start_source"] += histogram(5*behavior+source,new & valid,a["episode_start_source"].size).reshape(a["episode_start_source"].shape)
    for b in range(len(BEHAVIORS)):
        stats.starts[b].update(counted_cursors(cursor[new & (behavior==b)]))
    for i,name in enumerate(EVENTS):
        eligible = good & known if name in HISTORY_EVENTS else good
        flagged = (data["contact_events"] & (1<<i)) != 0
        a["events"][...,i] += histogram(group,eligible & flagged,a["valid"].size).reshape(a["valid"].shape)
        a["event_denominator"][...,i] += histogram(group,eligible,a["valid"].size).reshape(a["valid"].shape)
    if "hand_peak_normal_n" in data:
        for side in range(2):
            force = data["hand_peak_normal_n"][...,side]
            if not np.isfinite(force[valid]).all():
                raise ValueError("Nonfinite measured peak contact load on a valid solve")
            a["load_n"][...,side] += histogram(group,valid,a["valid"].size).reshape(a["valid"].shape)
            bins, weights = group[valid], force[valid]
            a["load_sum"][...,side] += np.bincount(bins,weights=weights,minlength=a["valid"].size).reshape(a["valid"].shape)
            peaks = np.zeros(a["valid"].size)
            np.maximum.at(peaks,bins,weights)
            stats.load_peak[...,side] = np.maximum(stats.load_peak[...,side],peaks.reshape(a["valid"].shape))
    if (data["physical_substeps"] < 0).any() or (valid & ((data["physical_substeps"]!=10) | data["numerical_failure"] | data["overflow"])).any():
        raise ValueError("An invalid solve was counted as valid")
    linked_valid = valid & ~new
    linked_valid[0] &= False if prior is None else prior["valid"]
    linked_valid[1:] &= valid[:-1]
    last_fingers = command_summary(stats,data,group,valid,linked_valid,None if prior is None else prior["fingers"])
    streak = np.zeros(lanes,dtype=np.int64) if prior is None else prior["streak"]
    has_valid = np.zeros(lanes,dtype=bool) if prior is None else prior["has_valid"]
    for k in range(t):
        has_valid &= ~new[k]
        n["unique_episodes_with_valid_transitions"] += int((valid[k] & ~has_valid).sum())
        has_valid |= valid[k]
        streak = np.where(valid[k], np.where(new[k],0,streak)+1, 0)
        for h in HORIZONS:
            stats.window[h] += int((streak>=h).sum())
    return dict(valid=valid[-1].copy(),done=done[-1].copy(),ids=ids[-1].copy(),cursor=cursor[-1].copy(),
                behavior=behavior[-1].copy(),fingers=last_fingers,streak=streak,has_valid=has_valid)


def read_run(directory, meta, verify_hashes, shard_hashes):
    result, prior, tick = Counts(), None, 0
    run_prefix = episode_prefix(meta["split"], meta["run_id"])
    lanes = meta.get("lane_count",meta.get("num_envs"))
    if meta.get("episode_prefix",run_prefix)!=run_prefix or not meta["shards"]:
        raise ValueError("Missing physical lineage or shards")
    if meta.get("actor_updates",0) or meta.get("critic_updates",0):
        raise ValueError("Policy parameters were updated during physical collection")
    small = ("valid","done","episode_id","cursor","next_cursor","behavior","distribution","contact_mode",
             "current_contact_known","current_contact_mode","end_contact_mode","contact_label_valid",
             "contact_events","physical_substeps","hand_peak_normal_n","u","aux",*FAILURES)
    for entry in meta["shards"]:
        path = directory / entry["file"]
        sha = entry["sha256"]
        if sha in shard_hashes or (verify_hashes and digest(path)!=sha):
            raise ValueError(f"Duplicated shard content or failed SHA-256: {path}")
        shard_hashes.add(sha)
        payload = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        if (payload["split"]!=meta["split"] or payload["run_id"]!=meta["run_id"] or
                payload["first_tick"]!=tick or entry["first_tick"]!=tick):
            raise ValueError(f"Shard lineage or order differs from manifest: {path}")
        data = {k:payload["data"][k].numpy() for k in small if k in payload["data"]}
        if any(v.shape[:2]!=(entry["steps"],lanes) for v in data.values()):
            raise ValueError(f"Shard leading dimensions differ from manifest: {path}")
        prior = observe(result,data,prior,run_prefix,meta["reference_ranges"])
        if int(data["valid"].sum())!=entry["valid"]:
            raise ValueError(f"Valid transition count differs from receipt: {path}")
        tick += entry["steps"]
    n = result.number
    if (n["valid_transitions"] != meta["valid_transitions"] or
            n["attempted_controls"] != meta.get("attempted_controls",tick*lanes) or
            tick != meta.get("controls_requested_per_lane",tick)):
        raise ValueError("Aggregate acquired controls differ from the sealed run")
    for horizon, count in meta.get("window_counts",{}).items():
        if result.window[int(horizon)] != count:
            raise ValueError(f"Full-window count differs from sealed receipt, H={horizon}")
    return result


def coverage(directories, verify_hashes=False):
    splits = {}
    ranges, identities, shard_hashes, receipts = {}, set(), set(), []
    contract = None
    for directory in map(Path,directories):
        path = directory/"manifest.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        split, run_id = meta["split"], meta["run_id"]
        if meta["status"] != "PASS" or split not in SPLITS or (split,run_id) in identities:
            raise ValueError(f"Unsealed, repeated or unknown physical run: {directory}")
        identities.add((split,run_id))
        for key, names in (("behavior_names",BEHAVIORS),("event_names",EVENTS),
                           ("distribution_names",DISTRIBUTIONS),("contact_mode_names",MODES)):
            if tuple(meta.get(key,names)) != tuple(names):
                raise ValueError(f"Unrecognized label semantics: {key}")
        common = tuple(meta.get(k) for k in ("reference_sha256","scene_sha256","teacher_sha256","split_manifest_sha256"))
        if contract is not None and common!=contract:
            raise ValueError("Physical runs use inconsistent scene, reference, teacher or split contracts")
        contract = common
        intervals = [tuple(pair) for pair in meta["reference_ranges"]]
        if split in ranges and intervals!=ranges[split]:
            raise ValueError("Within-split source blocks disagree")
        ranges[split] = intervals
        if "split_ranges" in meta and meta["reference_ranges"]!=meta["split_ranges"][split]:
            raise ValueError("Captured and registered source blocks disagree")
        sealed_audit = {}
        if "audit_sha256" in meta:
            audit_path = directory/meta["audit"]
            if digest(audit_path)!=meta["audit_sha256"]:
                raise ValueError("Sealed acquisition audit digest mismatch")
            sealed_audit = json.loads(audit_path.read_text(encoding="utf8"))
        stats = read_run(directory,meta,verify_hashes,shard_hashes)
        for key, row in (("attempted_controls","attempted_controls"),("completed_controls","completed_controls"),
                         ("valid_transitions","valid_transitions"),("physical_episodes","unique_observed_episodes"),
                         ("solver_substeps","solver_substeps")):
            if key in sealed_audit and sealed_audit[key]!=stats.number[row]:
                raise ValueError(f"Physical coverage and sealed acquisition audit disagree: {key}")
        registered_starts = meta.get("start_ids")
        if registered_starts is not None and any(set(observed)-set(registered_starts) for observed in stats.starts):
            raise ValueError("An observed physical episode start is outside its registered RSI bank")
        teacher_hash = meta.get("teacher_initial_state_sha256")
        if teacher_hash is not None and teacher_hash!=meta.get("teacher_final_state_sha256"):
            raise ValueError("Frozen teacher state digest changed during data collection")
        splits.setdefault(split,Counts()).add(stats)
        receipts.append(dict(directory=str(directory),manifest_sha256=digest(path),split=split,run_id=run_id,
            backend=meta.get("backend"), shards=len(meta["shards"]), seed=meta.get("seed"),
            behavior_seed=meta.get("behavior_seed"), reference_ranges=intervals,
            registered_rsi_starts=registered_starts, teacher_initial_state_sha256=teacher_hash,
            teacher_final_state_sha256=meta.get("teacher_final_state_sha256"), accounting=dict(stats.number),
            distinct_full_windows={str(h):stats.window[h] for h in HORIZONS}))
    intervals = sorted((lo,hi,split) for split,rows in ranges.items() for lo,hi in rows)
    if not intervals or any(lo>=hi for lo,hi,_ in intervals) or any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
        raise ValueError("Empty, invalid or overlapping reference partitions")
    return dict(status="PASS",report_kind="descriptive physical Replay coverage",version=1,
        shard_sha256_recomputed=verify_hashes,distinct_shards=len(shard_hashes),
        reference_sha256=contract[0],scene_sha256=contract[1],teacher_sha256=contract[2],split_manifest_sha256=contract[3],
        definitions=dict(interval="Any loaded hand-object contact during the ten 2 ms solves, threshold 0.05 N.",
            source="Endpoint of the preceding solve, unknown at RSI reset or after missing endpoint evidence.",
            end="Loaded hands at the final solve of this interval; unknown includes an invalid endpoint measurement.",
            events="Overlapping measured event counts. Establishment, release and recontact require a known source. Other events use endpoint-qualified valid controls.",
            event_rules=dict(approach="No interval contact, absolute closest tracked surface distance falls by more than 0.2 mm and ends below 25 mm.",
                stable_left_right="At least one region of the named hand is loaded in at least 8 of 10 solves, with the opposite hand unloaded throughout.",
                bilateral="Each hand loaded at least once during the interval; simultaneity is only established by a both-hand endpoint label.",
                static_hold="Loaded endpoint and object speed below 0.05 m/s and angular speed below 1 rad/s.",
                translation_rotation="Endpoint object linear speed above 0.05 m/s or angular speed above 1 rad/s, counted as separate flags.",
                sliding="Loaded endpoint with maximum measured tangential contact-point speed above 0.01 m/s.",
                establishment="Known unloaded source becomes a loaded endpoint.",
                recontact="Establishment following a previously loaded interval in the same observed episode.",
                release="At least one hand loaded at the known source is absent from the measured endpoint."),
            episode_starts="Cursor histograms count observed first rows, including invalid physical attempts. First-interval histograms count valid rows at those same starts.",
            windows="Unique lane and start combinations at each full horizon. Windows may end on a valid terminal row and cross continuous shard boundaries.",
            excitation="Absolute issued wrist changes relative to previous wrist command. Finger changes use consecutive valid, issued joint positions within an episode. Active sides require both measurements.",
            command_thresholds=dict(zip(EXCITATION,EXCITATION_THRESHOLDS)),
            scope="All counts refer to the supplied frozen-controller acquisitions of one source clip. Training budgets count train transitions only."),
        totals=dict(attempted_controls=sum(s.number["attempted_controls"] for s in splits.values()),
                    completed_controls=sum(s.number["completed_controls"] for s in splits.values()),
                    valid_transitions_all_splits=sum(s.number["valid_transitions"] for s in splits.values()),
                    valid_training_transitions=splits["train"].number["valid_transitions"] if "train" in splits else 0,
                    solver_substeps=sum(s.number["solver_substeps"] for s in splits.values()),
                    unique_observed_episodes=sum(s.number["unique_observed_episodes"] for s in splits.values())),
        runs=receipts, splits={name:stats.report() for name,stats in splits.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset",type=Path,action="append",required=True,help="Sealed physical run. Repeat for each run.")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--threads",type=int,default=4)
    cli.add_argument("--verify-sha256",action="store_true",help="Additionally read and hash every complete shard.")
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("CPU thread count must be positive")
    if any(args.output.resolve().is_relative_to(d.resolve()) for d in args.dataset):
        cli.error("Write the report outside the sealed dataset directories")
    torch.set_num_threads(args.threads)
    report = coverage(args.dataset,args.verify_sha256)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,report)
    print(json.dumps(report["totals"]),flush=True)


if __name__ == "__main__":
    main()
