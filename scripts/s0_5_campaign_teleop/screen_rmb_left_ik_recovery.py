"""Replay the frozen original-START cohort with opt-in left-only IK recovery.

The companion cohort, witness and native bridge directories are explicit inputs.
Rows without certified re-execution still reference their original archive.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from dexgym.tasks.direct.wholebody_s05.p02.model import COUPLING_LIMIT
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from reprocess_sdk_hand_zero import verified_manifest
from screen_causal_rmb_physics import MAX_STEP_RAD, Reason, TICK_NS, output_arrays, read_arrays
from screen_rmb_submillimeter import DYNAMIC_LIMIT_M
from sdk_hand_zero_projection import HandZeroProjection


POSITION_TOL_MM = 10.
ORIENTATION_TOL_DEG = 5.
EXPECTED_COHORT = 116_613
EXPECTED_ELIGIBLE = 2_241
ACTIVE_STATUS_NAMES = ("ACTIVE", "LIMITED_ACTIVE")

NATIVE_FIELDS = ("tick_ns", "root_tick_index", "joint_valid", "start_active", "generation", "segment",
                 "q_nominal", "native_status", "native_marvin_tcp_target", "native_marvin_tcp_target_mask")
REFERENCE_FIELDS = ("tick_ns", "nominal_valid", "source_nominal_valid", "q_nominal",
                    "wrist_reach_allowed", "wrist_out_of_reach", "five_frame_candidate")
PHYSICS_FIELDS = ("tick_ns", "physical_valid", "history_valid", "reason")
TRACE_FIELDS = ("q_issued", "q_actual", "qd_actual", "q_servo_target", "q_substep", "qd_substep", "physical_substeps",
                "substep_observed", "clearance_substep_m", "penetration_substep_m", "joint_margin_substep_rad",
                "coupling_margin_substep_rad", "physical_segment", "reset_boundary")


def load(path):
    return json.loads(path.read_bytes())


def read_table(entry, fields):
    path, manifest = verified_manifest(entry)
    arrays = [read_arrays(path.parent, part, fields) for part in manifest["partitions"]]
    return {key: np.concatenate([a[key] for a in arrays]) for key in fields}, manifest


def all_roots(parent):
    return [row for side in ("Train", "Validation") for row in parent["splits"][side]["roots"]]


def trigger_mask(native, old, meta):
    codes = meta["native"]["status_codes"]
    active = [codes[name] for name in ACTIVE_STATUS_NAMES]
    lane = native["native_status"]
    return ((lane[:, 0] == codes["NATIVE_ARM_HOLD"])
            & np.isin(lane[:, 1:], active).all(1)
            & (old["reason"] == Reason.NOMINAL_UNAVAILABLE))


def continuity_blocks(native, eligible):
    cuts = np.r_[0, np.flatnonzero((np.diff(native["tick_ns"]) != TICK_NS)
                                  | (np.diff(native["generation"]) != 0)
                                  | (np.diff(native["segment"]) != 0)) + 1, len(eligible)]
    return [(int(s), int(e)) for s, e in zip(cuts[:-1], cuts[1:], strict=True) if eligible[s:e].any()]


def qualify_arms(options, probe, coupling):
    low, high = probe.soft
    return [q for q in options if (q >= low - 1e-10).all() and (q <= high + 1e-10).all()
            and (coupling @ q <= COUPLING_LIMIT).all()]


def static_rejection(screen, q):
    if not bool(screen.guard.positions_valid(torch.from_numpy(q[None]))[0]):
        return "ALTERNATE_NOMINAL_LIMIT"
    gap = screen.guard.sweep.pose_gap(q)
    if not np.isfinite(gap) or gap < screen.sampled_clearance_m:
        return "ALTERNATE_NOMINAL_CLEARANCE"
    screen.robot.set(q, contacts=True)
    if any(contact.dist < -1e-9 for contact in screen.robot.data.contact):
        return "ALTERNATE_NOMINAL_CONTACT"
    return ""


def proposal(screen, probe, coupling, hand_projector, solve, pose_error, raw, goal, witness, home):
    prior = screen.last_q
    if prior is None:
        return None, "ORIGINAL_NOT_CHOSEN", "NO_CONTIGUOUS_SAFE_SEED"
    projected, _ = hand_projector.project(raw.astype(np.float32))
    if projected is None:
        return None, "ORIGINAL_NOT_CHOSEN", "SHARED_HAND_PROJECTION_UNRESOLVED"
    fixed = projected.astype(float)
    np.testing.assert_array_equal(fixed[:14], raw[:14])
    if np.any(np.abs(fixed[7:] - prior[7:]) > MAX_STEP_RAD[7:] + 1e-9):
        return None, "ORIGINAL_NOT_CHOSEN", "SHARED_RIGHT_OR_HAND_COMMAND_RATE"

    seed = prior[:7]
    _, candidates = solve(probe, screen.robot, coupling, goal, seed, home, 1)
    options = [s.q for s in candidates]
    if pose_error(probe, witness, goal)[0] <= probe.profile.fk_position_tolerance_m * 1000:
        if pose_error(probe, witness, goal)[1] <= np.rad2deg(probe.profile.fk_orientation_tolerance_rad):
            options.append(witness)
    options = qualify_arms(options, probe, coupling)
    if not options:
        return None, "ORIGINAL_NOT_CHOSEN", "NO_EXACT_5_DEG_BRANCH_AT_REPLAY"
    options.sort(key=lambda q: (np.max(np.abs(q - seed)), np.linalg.norm(q - seed)))
    tried = set()
    failed = Counter()
    for q_goal in options:
        fingerprint = tuple(np.round(q_goal, 5))
        if fingerprint in tried:
            continue
        if len(tried) == 16:
            break
        tried.add(fingerprint)
        scale = max(1., float(np.max(np.abs(q_goal - seed) / (MAX_STEP_RAD[:7] * .96))))
        left = seed + (q_goal - seed) / scale
        if not qualify_arms([left], probe, coupling):
            failed["LEFT_5_DEG_REJOIN_LIMIT"] += 1
            continue
        q = fixed.copy()
        q[:7] = left
        tag = static_rejection(screen, q)
        if tag:
            failed[tag] += 1
            continue
        np.testing.assert_array_equal(q[7:], fixed[7:])
        return q, "EXACT_IK" if scale == 1. else "RATE_LIMITED_REJOIN", ""
    return None, "ORIGINAL_NOT_CHOSEN", failed.most_common(1)[0][0]


def add_paths(args):
    sys.path[:0] = [str(args.cohort.parent), str(args.witness), str(args.probe)]


def parse():
    p = ArgumentParser(description=__doc__)
    for key in ("cohort", "witness", "probe", "assets", "out"):
        p.add_argument(f"--{key}", type=lambda q: Path(q).resolve(), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--root", help="Internal single-root worker")
    return p.parse_args()


def replay_root(args, parent, job):
    from probe import Probe
    from scan_hold import get_solutions, legal_ranges, metrics, robot_model
    from screen_margin5 import ArmedReachScreen, ReachStop

    torch.set_num_threads(1)
    root = next(r for r in all_roots(parent) if r["root"] == job["root"])
    assert root["manifests"]["native"]["sha256"] == job["native_sha256"]
    assert root["manifests"]["physical"]["sha256"] == job["physical_sha256"]
    native, meta = read_table(root["manifests"]["native"], NATIVE_FIELDS)
    ref, _ = read_table(root["manifests"]["reference"], REFERENCE_FIELDS)
    old, _ = read_table(root["manifests"]["physical"], PHYSICS_FIELDS)
    np.testing.assert_array_equal(native["tick_ns"], ref["tick_ns"])
    np.testing.assert_array_equal(native["tick_ns"], old["tick_ns"])
    witness_path = Path(job["static_npz"])
    if file_sha(witness_path) != job["static_sha256"]:
        raise ValueError("Frozen alternate-branch witness identity changed")
    with np.load(witness_path, allow_pickle=False) as data:
        ids = data["row"][data["exact_5"]]
        targets = data["exact_options_q"][data["exact_5"]]
        np.testing.assert_array_equal(native["tick_ns"][ids], data["tick_ns"][data["exact_5"]])
    if len(ids) != job["eligible_count"] or not trigger_mask(native, old, meta)[ids].all():
        raise ValueError("Witness is not attached to the original left-only HOLD population")
    assert ref["wrist_reach_allowed"][ids].all() and native["native_marvin_tcp_target_mask"][ids, 0].all()
    n = len(native["tick_ns"])
    eligible = np.zeros(n, dtype=bool)
    eligible[ids] = True
    witness = dict(zip(ids, targets, strict=True))
    blocks = continuity_blocks(native, eligible)
    if [list(b) for b in blocks] != job["simulation_blocks"]:
        raise ValueError("Source continuity differs from the plan")

    probe = Probe(args.probe)
    robot = robot_model(args.assets.parent)
    coupled = legal_ranges(probe, robot)
    home = np.asarray(meta["signed_home_q"], dtype=float)[:7]
    hand_projector = HandZeroProjection(robot)
    screen = ArmedReachScreen(robot, sampled_clearance_m=0.)
    candidate = old["physical_valid"].copy()
    physical = old["physical_valid"].copy()
    history = (old["history_valid"] & ref["five_frame_candidate"]).copy()
    root_reason = old["reason"].copy()
    reason_map = {code.value: code.name for group in (Reason, ReachStop) for code in group}
    recovered = Counter()
    context = Counter()
    decisions = {}
    traces = []
    src = {k: native[k] for k in ("tick_ns", "joint_valid", "start_active", "generation", "segment")}
    src.update({k: ref[k] for k in ("q_nominal", "nominal_valid", "source_nominal_valid",
                                    "wrist_reach_allowed", "wrist_out_of_reach")})
    for start, end in blocks:
        screen.boundary()
        screen.last_tick = screen.last_segment = None
        feed = {k: v[start:end] for k, v in src.items()}
        feed["q_nominal"] = feed["q_nominal"].astype(float)
        feed["nominal_valid"] = feed["nominal_valid"].copy()
        readback = output_arrays(feed["tick_ns"])
        tracked_length = 0
        for i, j in enumerate(range(start, end)):
            pick = "ORIGINAL"
            outcome = ""
            if eligible[j]:
                q, pick, outcome = proposal(screen, probe, coupled, hand_projector, get_solutions,
                    metrics, native["q_nominal"][j].astype(float), native["native_marvin_tcp_target"][j, 0],
                    witness[j], home)
                if q is not None:
                    feed["q_nominal"][i] = q
                    feed["nominal_valid"][i] = True
            rc = screen.run_row(feed, i, readback)
            complete = rc == Reason.COMPLETE
            substeps = int(readback["physical_substeps"][i])
            readback["reason"][i] = rc.value
            root_reason[j] = rc.value
            physical[j] = complete
            qualified = complete
            if eligible[j]:
                err = None
                if pick != "ORIGINAL_NOT_CHOSEN" and substeps:
                    err = metrics(probe, readback["q_actual"][i, :7], native["native_marvin_tcp_target"][j, 0])
                if pick == "ORIGINAL_NOT_CHOSEN":
                    assert not complete and not substeps
                else:
                    assert not readback["reset_boundary"][i], "Recovery must continue the measured trajectory"
                    if not complete:
                        outcome = rc.name
                    elif err[0] > POSITION_TOL_MM or err[1] > ORIENTATION_TOL_DEG:
                        outcome = "PHYSICS_COMPLETE_TRACKING_MISSED"
                    else:
                        outcome = "RECOVERED_TRACKING"
                qualified = outcome == "RECOVERED_TRACKING"
                recovered[outcome] += 1
                decisions[j] = {"row": int(native["root_tick_index"][j]), "tick_ns": int(native["tick_ns"][j]),
                                "mode": pick, "outcome": outcome, "sim_reason": rc.name, "substeps": substeps,
                                "left_error_mm_deg": err, "physical_complete": complete}
            else:
                np.testing.assert_array_equal(feed["q_nominal"][i], ref["q_nominal"][j])
                if old["physical_valid"][j] != complete:
                    context[f"{'gained' if complete else 'lost'}:{rc.name}"] += 1
            if complete:
                assert substeps == 10 and readback["substep_observed"][i].all()
                assert np.all(readback["clearance_substep_m"][i] > -DYNAMIC_LIMIT_M)
            else:
                screen.boundary()
            candidate[j] = qualified
            tracked_length = (1 if readback["reset_boundary"][i] else tracked_length + 1) if qualified else 0
            history[j] = tracked_length >= 5 and ref["five_frame_candidate"][j]
        traces.append({"root_tick_index": native["root_tick_index"][start:end], "tick_ns": feed["tick_ns"],
                       "eligible": eligible[start:end], "candidate_valid": candidate[start:end],
                       "candidate_history_valid": history[start:end], "reason": readback["reason"],
                       **{k: readback[k] for k in TRACE_FIELDS}})

    assert len(decisions) == len(ids) and not (candidate & ~physical).any()
    np.testing.assert_array_equal(candidate[ids], [decisions[j]["outcome"] == "RECOVERED_TRACKING" for j in ids])
    target_dir = args.out / root["root"].removeprefix("capture:")
    overlay = target_dir / "physical-overlay.npz"
    np.savez_compressed(overlay, **{k: np.concatenate([tr[k] for tr in traces]) for k in traces[0]},
                        accepted_root_tick_index=native["root_tick_index"][candidate],
                        five_frame_root_tick_index=native["root_tick_index"][history])
    audit = target_dir / "eligible-ledger.json"
    write_json(audit, list(decisions.values()))
    totals = {"original_complete": int(old["physical_valid"].sum()), "new_physical_complete": int(physical.sum()),
              "new_candidate_usable": int(candidate.sum()), "five_frame_candidate_usable": int(history.sum()),
              "new_physical_complete_on_eligible": int(physical[eligible].sum()),
              "new_candidate_usable_on_eligible": int(candidate[eligible].sum()),
              "old_five_frame_on_original_candidates": int((old["history_valid"] & ref["five_frame_candidate"]).sum())}
    result = {**job, "counts": totals, "eligible_outcomes": dict(recovered), "context_changes": dict(context),
              "replayed_physical_reasons": dict(Counter(reason_map[int(v)] for v in root_reason)),
              "overlay": {"path": str(overlay), "sha256": file_sha(overlay)},
              "eligible_ledger": {"path": str(audit), "sha256": file_sha(audit)},
              "parent_reference": root["manifests"]["reference"], "parent_physical": root["manifests"]["physical"]}
    write_json(target_dir / "receipt.json", result)
    print(job["root"], totals, dict(recovered), dict(context), flush=True)


def run_cohort(args, parent, plan):
    jobs = plan["jobs"]
    if len({j["root"] for j in jobs}) != len(jobs) or sum(j["eligible_count"] for j in jobs) != EXPECTED_ELIGIBLE:
        raise ValueError("Plan does not preserve the original eligible population")
    archived = {r["root"]: r for r in all_roots(parent)}
    command = [sys.executable, "-u", str(Path(__file__).resolve())]
    command += [item for field in ("cohort", "witness", "probe", "assets", "out")
                for item in ("--" + field, str(getattr(args, field)))]

    def worker(job):
        target = args.out / job["root"].removeprefix("capture:")
        with (target / "mujoco.log").open("x") as log:
            result = subprocess.run(command + ["--root", job["root"]], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{job['root']}: {target / 'mujoco.log'}")
        return load(target / "receipt.json")

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker, job) for job in jobs]):
            result = future.result()
            key = result["root"]
            results[key] = result
            print(key, result["eligible_outcomes"], result["context_changes"], flush=True)

    splits = {}
    total = Counter()
    reasons = Counter()
    contexts = Counter()
    ledger_path = args.out / "eligible-outcomes.csv"
    with ledger_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "root", "root_tick_index", "tick_ns", "mode", "outcome", "mujoco_reason",
                    "physical_substeps", "left_error_mm", "left_error_deg"])
        for split in ("Train", "Validation"):
            prior = parent["splits"][split]
            old = prior["counts"]
            totals = Counter(planned=old["planned"], old_complete=old["complete"], new_physical_complete=old["complete"],
                             new_candidate_usable=old["complete"], old_history=old["five_frame_complete_from_frozen_candidates"],
                             new_history=old["five_frame_complete_from_frozen_candidates"])
            per_reason = Counter()
            per_context = Counter()
            for r in prior["roots"]:
                if r["root"] not in results:
                    continue
                result = results[r["root"]]
                c = result["counts"]
                totals["affected_roots"] += 1
                totals["replayed_spans"] += len(result["simulation_blocks"])
                totals["replayed_rows"] += result["rows_in_blocks"]
                totals["eligible"] += result["eligible_count"]
                totals["new_physical_complete"] += c["new_physical_complete"] - c["original_complete"]
                totals["new_candidate_usable"] += c["new_candidate_usable"] - c["original_complete"]
                totals["new_history"] += c["five_frame_candidate_usable"] - c["old_five_frame_on_original_candidates"]
                totals["eligible_physical_complete"] += c["new_physical_complete_on_eligible"]
                totals["eligible_tracking_recovered"] += c["new_candidate_usable_on_eligible"]
                per_reason.update(result["eligible_outcomes"])
                per_context.update(result["context_changes"])
                entry = result["eligible_ledger"]
                path = Path(entry["path"])
                assert file_sha(path) == entry["sha256"]
                for row in load(path):
                    w.writerow([split, result["root"], row["row"], row["tick_ns"], row["mode"], row["outcome"],
                                row["sim_reason"], row["substeps"], *(row["left_error_mm_deg"] or ("", ""))])
            splits[split] = {"counts": dict(totals), "eligible_outcomes": dict(per_reason), "context_changes": dict(per_context)}
            reasons.update(per_reason)
            contexts.update(per_context)
            total.update(totals)

    assert sum(reasons.values()) == total["eligible"] == EXPECTED_ELIGIBLE
    assert total["eligible_tracking_recovered"] == reasons["RECOVERED_TRACKING"]
    assert total["planned"] == EXPECTED_COHORT
    summary = {"scope": "DIAGNOSTIC_ONLY", "training_authority": False, "formal_coverage_credit": False,
               "parent_cohort_sha256": file_sha(args.cohort), "recovery_source_sha256": file_sha(Path(__file__)),
               "hold_evidence_sha256": plan["hold_audit_sha256"], "plan_sha256": file_sha(args.out / "plan.json"),
               "denominators": parent["original_hmb_totals"], "source_start_and_targets_unchanged": True,
               "soft_joint_margin_deg": 5., "hard_joint_and_coupling_constraints_unchanged": True,
               "eligible_tracking_gate_mm_deg": [POSITION_TOL_MM, ORIENTATION_TOL_DEG],
               "only_alternate_on_original_left_hold_and_original_static_witness": True,
               "no_reference_reset_at_alternate_rows": True,
               "split_counts": splits, "totals": dict(total), "eligible_outcomes": dict(reasons),
               "context_changes": dict(contexts), "eligible_ledger_sha256": file_sha(ledger_path)}
    write_json(args.out / "recovery-summary.json", summary)
    write_json(args.out / "candidate-overlay-manifest.json", {"summary": summary,
        "base_cohort": {"path": str(args.cohort), "sha256": file_sha(args.cohort)},
        "replayed": {k: results[k] for k in sorted(results)},
        "untouched": {key: r["manifests"] for key, r in archived.items() if key not in results}})
    print("TOTAL", dict(total), "REASONS", dict(reasons), "CONTEXT", dict(contexts), flush=True)


def main():
    args = parse()
    add_paths(args)
    parent = load(args.cohort)
    plan = load(args.out / "plan.json")
    if (file_sha(args.cohort) != plan["input_cohort_sha256"]
            or file_sha(args.witness / "left-hold-summary.json") != plan["hold_audit_sha256"]):
        raise ValueError("Frozen input or diagnostic witness audit hash differs")
    if args.root is None:
        run_cohort(args, parent, plan)
    else:
        job = next(x for x in plan["jobs"] if x["root"] == args.root)
        replay_root(args, parent, job)


if __name__ == "__main__":
    main()
