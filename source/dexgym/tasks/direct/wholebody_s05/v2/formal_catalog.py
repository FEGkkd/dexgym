"""Pack the latest signed recovery overlay into separate mmap-able Train and Validation banks."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from .reference import CALIBRATION, GEOMETRY, ManifestArrays, PINCH_APERTURE_MAX, sha256_file
from .task import feature_geometry
from ..v1.learning.catalog import FrameCatalog
from ..v1.rmb.build import MODEL_SHA
from ..v1.rmb.schema import TICK_NS, write_json
from ..v1.task.geometry import GeometryVelocity
from ..v1.task.observation import TargetFrame, VelocityMask
from ...hand2_cube_supermimic.rotations import mv


OVERLAY_SHA = "7e1e66f49cc959aa354ee28dff1fe51afb144ebcdcb5bb464bdf252290687e3b"
SPLITS = {"Train": (24, 68935, 63057), "Validation": (8, 24684, 23300)}
VELOCITY = ("wrist_linear_velocity", "wrist_angular_velocity", "world_tip_velocity")
HUMAN = tuple("human_" + name + mask for name in (*GEOMETRY, *VELOCITY) for mask in ("", "_mask"))
HOLD_TICKS = 64


class FormalFrameCatalog(FrameCatalog):
    """Index fixed-target fixtures without duplicating the archived motion arrays."""

    def held_cursor(self, index):
        return len(self.source) + index * HOLD_TICKS

    def decode(self, cursor):
        offset = cursor - len(self.source)
        fixed = offset >= 0
        row = torch.where(fixed, offset.div(HOLD_TICKS, rounding_mode="floor"), cursor)
        return row, fixed, offset.remainder(HOLD_TICKS)

    def intervals_remaining(self, cursor):
        row, fixed, offset = self.decode(cursor)
        return torch.where(fixed, HOLD_TICKS - offset, self.remaining[row])

    def target(self, cursor):
        row, fixed, offset = self.decode(cursor)
        target = super().target(row)
        if not fixed.any():
            return target
        active_history = fixed & offset.gt(0)
        fixed_generation = (1 << 40) + row
        velocity = GeometryVelocity(
            *(torch.where(fixed.view(-1, *([1] * (v.ndim - 1))), 0., v) for v in target.velocity)
        )
        masks = VelocityMask(
            torch.where(fixed[:, None], active_history[:, None], target.velocity_mask.wrist),
            torch.where(fixed[:, None, None], active_history[:, None, None], target.velocity_mask.tips),
        )
        valid = torch.stack((target.nominal_valid[:, 0], torch.where(
            fixed, active_history, target.nominal_valid[:, 1])), -1)
        return target._replace(
            nominal_velocity=torch.where(fixed[:, None], 0., target.nominal_velocity),
            nominal_valid=valid, velocity=velocity, velocity_mask=masks,
            generation=torch.where(fixed, fixed_generation, target.generation),
            tick_ns=target.tick_ns + torch.where(fixed, offset * TICK_NS, 0),
        )


def read_json(path):
    return json.loads(Path(path).read_bytes())


def verified(entry):
    bank = ManifestArrays(entry["path"])
    if bank.sha256 != entry["sha256"]:
        raise ValueError(f"Changed root manifest: {bank.path}")
    return bank


def joined(bank, names):
    return {name: np.concatenate([bank.array(key, name) for key in bank.partitions]) for name in names}


def aligned(*banks):
    signatures = []
    for bank in banks:
        signatures.append([(p["key"], p["rows"], p["source_manifest_sha256"]) for p in bank.partitions.values()])
    if not all(x == signatures[0] for x in signatures):
        raise ValueError("Native targets, projected commands and physics disagree on partition lineage")


def root_data(record, recovered):
    refs = record["manifests"]
    native, ref, physics = [verified(refs[key]) for key in ("native", "reference", "physical")]
    aligned(native, ref, physics)
    if (physics.manifest["candidate_manifest_sha256"] != ref.sha256
            or ref.manifest["parent_reference"]["sha256"] != native.sha256
            or float(physics.manifest["sampled_clearance_min_m"]) != -.001
            or not all(x.manifest["root"] == record["root"] and x.manifest["split"] == record["split"]
                       and x.manifest["signed_model_sha256"] == MODEL_SHA for x in (native, ref, physics))):
        raise ValueError(f"Frozen model, Servo lane or candidate identity differs: {record['root']}")
    raw = joined(native, ("root_tick_index", "tick_ns", "generation", "segment", "safety_permission", "joint_valid",
                          "start_active", "stream_valid", "stream_age_ns", "stream_age_mask", *HUMAN))
    projection = joined(ref, ("tick_ns", "q_nominal", "wrist_reach_allowed", "five_frame_candidate"))
    measured = joined(physics, ("tick_ns", "physical_valid", "history_valid", "q_issued", "q_actual",
                                "q_start", "qd_start", "reset_boundary", "physical_substeps"))
    t = raw["tick_ns"]
    ids = raw["root_tick_index"]
    np.testing.assert_array_equal(t, projection["tick_ns"])
    np.testing.assert_array_equal(t, measured["tick_ns"])
    np.testing.assert_array_equal(ids, np.arange(len(t)))
    qualified = measured["physical_valid"].copy()
    history = (measured["history_valid"] & projection["five_frame_candidate"]).copy()
    before = qualified.copy()
    nominal = projection["q_nominal"].copy()
    np.testing.assert_array_equal(nominal[before], measured["q_issued"][before])
    tracked_overrides = 0
    if recovered is not None:
        entry = recovered["overlay"]
        if sha256_file(entry["path"]) != entry["sha256"]:
            raise ValueError("Changed recovery overlay")
        with np.load(entry["path"], allow_pickle=False) as a:
            oi = a["root_tick_index"]
            if np.any(np.diff(oi) <= 0) or np.any((oi < 0) | (oi >= len(t))):
                raise ValueError("Recovery overlay root indices are invalid")
            np.testing.assert_array_equal(t[oi], a["tick_ns"])
            keep = a["candidate_valid"]
            assert (a["physical_substeps"][keep] == 10).all() and a["substep_observed"][keep].all()
            assert (a["clearance_substep_m"][keep] > -.001).all()
            active = a["eligible"] & keep
            fixed = keep & ~a["eligible"]
            tracked_overrides = int(active.sum())
            np.testing.assert_array_equal(a["q_issued"][fixed], nominal[oi[fixed]])
            qualified[oi] = keep
            history[oi] = a["candidate_history_valid"]
            nominal[oi[keep]] = a["q_issued"][keep]
            measured["physical_substeps"][oi] = a["physical_substeps"]
            measured["reset_boundary"][oi] = a["reset_boundary"]
            np.testing.assert_array_equal(ids[qualified], a["accepted_root_tick_index"])
            np.testing.assert_array_equal(ids[history], a["five_frame_root_tick_index"])
            assert int(qualified.sum()) == recovered["counts"]["new_candidate_usable"]
            assert tracked_overrides == recovered["counts"]["new_candidate_usable_on_eligible"]
    assert (measured["physical_substeps"][qualified] == 10).all() and not (history & ~qualified).any()
    assert (raw["joint_valid"][qualified] & raw["safety_permission"][qualified] & raw["start_active"][qualified]
            & projection["wrist_reach_allowed"][qualified]).all()
    # Physical Reset, non-admitted tick, source generation, segment, and real clock gaps split episodes.
    x = np.flatnonzero(qualified)
    clock = t[x]
    generation = raw["generation"][x]
    source_segment = raw["segment"][x]
    adjacent = np.zeros(len(x), dtype=bool)
    adjacent[1:] = ((np.diff(x) == 1) & (np.diff(clock) == TICK_NS)
                    & (np.diff(generation) == 0) & (np.diff(source_segment) == 0)
                    & ~measured["reset_boundary"][x[1:]])
    segment = np.cumsum(~adjacent, dtype=np.int64)
    remaining = FrameCatalog._lengths(np.ones(len(x), bool), segment, clock).astype("<i4")
    bank = {name: value[x] for name, value in raw.items()}
    bank.update(q_nominal=nominal[x], physical_reset=measured["reset_boundary"][x],
                served_history=history[x], continuity=adjacent, episode_segment=segment, remaining=remaining)
    previous = np.maximum(np.arange(len(x)) - 1, 0)
    bank["qd_nominal"] = np.where(adjacent[:, None], (nominal[x] - nominal[x[previous]]) / .02, 0.).astype("<f4")
    # The nominal pose of every retained row is an independently checked static reset witness.
    # Align causal velocity masks to the final physical/candidate segment, including partition seams.
    for name in VELOCITY:
        key = "human_" + name + "_mask"
        mask = bank[key]
        bank[key] = mask & adjacent.reshape((-1,) + (1,) * (mask.ndim - 1))
    for name, value in bank.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite packed bank field {record['root']} {name}")
    calibration = {name: native.manifest["calibration"][name] for name in CALIBRATION}
    info = {"root": record["root"], "split": record["split"], "retained_ticks": len(x),
            "frozen_five_frames": int(history.sum()), "segments": int(segment[-1]) if len(segment) else 0,
            "tracked_overrides": tracked_overrides, "source_ids_sha256": native.manifest["source_manifest_sha256"],
            "native": native.sha256, "nominal": ref.sha256, "physical": physics.sha256,
            "servo": physics.manifest["servo_signature"]["sha256"],
            "joint_names": native.manifest["joint_names"]}
    return bank, calibration, info


def build(overlay_path, output):
    if sha256_file(overlay_path) != OVERLAY_SHA:
        raise ValueError("This experiment requires the accepted 93,619-tick overlay")
    overlay = read_json(overlay_path)
    p = overlay["base_cohort"]
    if sha256_file(p["path"]) != p["sha256"] or overlay["summary"]["parent_cohort_sha256"] != p["sha256"]:
        raise ValueError("Changed 32-source parent bank")
    base = read_json(p["path"])
    output.mkdir(parents=True, exist_ok=False)
    calibration = None
    roots = set()
    provenance = set()
    for split, expected in SPLITS.items():
        arrays, info = defaultdict(list), []
        for index, record in enumerate(base["splits"][split]["roots"]):
            if record["root"] in roots:
                raise ValueError("Train/Validation overlap")
            roots.add(record["root"])
            bank, this_cal, evidence = root_data(record, overlay["replayed"].get(record["root"]))
            if evidence["source_ids_sha256"] in provenance:
                raise ValueError("Source manifest reused under a different recording identity")
            provenance.add(evidence["source_ids_sha256"])
            calibration = this_cal if calibration is None else calibration
            if this_cal != calibration:
                raise ValueError("Cross-recording geometry calibration mismatch")
            bank["source"] = np.full(len(bank["tick_ns"]), index, dtype="<i4")
            info.append(evidence)
            for k, v in bank.items():
                arrays[k].append(v)
            print(split, record["root"], evidence["retained_ticks"], evidence["frozen_five_frames"], flush=True)
        actual = (len(info), sum(row["retained_ticks"] for row in info), sum(row["frozen_five_frames"] for row in info))
        if expected != actual:
            raise ValueError(f"{split} retained counts {actual} differ from {expected}")
        folder = output / split.lower()
        folder.mkdir()
        hashes = {}
        for name, data in arrays.items():
            f = folder / f"{name}.npy"
            np.save(f, np.concatenate(data), allow_pickle=False)
            hashes[name] = sha256_file(f)
        if len({row["servo"] for row in info}) != 1 or any(row["joint_names"] != info[0]["joint_names"] for row in info):
            raise ValueError("Multiple Servo profiles or joint orders in one training bank")
        write_json(folder / "manifest.json", {"split": split, "overlay_sha256": OVERLAY_SHA,
            "parent_cohort_sha256": p["sha256"], "model_sha256": MODEL_SHA,
            "servo_signature_sha256": info[0]["servo"], "joint_names": info[0]["joint_names"], "calibration": calibration,
            "roots": info, "array_sha256": hashes, "retained_ticks": actual[1], "frozen_five_frames": actual[2]})
    write_json(output / "manifest.json", {split: sha256_file(output / split.lower() / "manifest.json") for split in SPLITS})


def load_catalog(path, device, *, split, holdout_roots=()):
    if sha256_file(path / "manifest.json") != read_json(path.parent / "manifest.json")[split]:
        raise ValueError("Packed bank manifest identity differs")
    m = read_json(path / "manifest.json")
    if m["split"] != split or m["overlay_sha256"] != OVERLAY_SHA:
        raise ValueError("Catalog scope mismatch")
    def field(name):
        f = path / f"{name}.npy"
        if sha256_file(f) != m["array_sha256"][name]:
            raise ValueError(f"Changed packed field {name}")
        # Map once, copy to a single shared tensor on this device, then gather per lane.
        a = np.load(f, mmap_mode="c", allow_pickle=False)
        assert len(a) == m["retained_ticks"]
        dtype = torch.float32 if np.issubdtype(a.dtype, np.floating) else None
        return torch.as_tensor(a, device=device, dtype=dtype)
    human = feature_geometry({name + suffix: field("human_" + name + suffix)
                              for name in GEOMETRY for suffix in ("", "_mask")})
    vm = VelocityMask(field("human_wrist_linear_velocity_mask") & field("human_wrist_angular_velocity_mask"),
                      field("human_world_tip_velocity_mask"))
    vv = GeometryVelocity(field("human_wrist_linear_velocity"),
                          mv(human.rotation, field("human_wrist_angular_velocity")), field("human_world_tip_velocity"))
    q, qd = field("q_nominal"), field("qd_nominal")
    source = field("source").long()
    clock = field("tick_ns").long()
    adjacent = field("continuity")
    permitted = field("safety_permission") & field("start_active")
    valid = torch.stack((permitted, adjacent), -1)
    generation = source * 1_000_000 + field("episode_segment").long()
    masks = human.geometry_mask
    active = (human.detail.pinch_aperture <= PINCH_APERTURE_MAX) & masks.pinch
    frames = TargetFrame(q, qd, valid, human, vv, masks, vm, field("stream_valid"),
                         field("stream_age_ns").float() * 1e-9, field("stream_age_mask"), permitted, active, generation, clock)
    root_ids = tuple(row["root"] for row in m["roots"])
    if not set(holdout_roots) <= set(root_ids) or (split != "Train" and holdout_roots):
        raise ValueError("World Model holdout must come from the Train catalog")
    held = tuple(i for i, key in enumerate(root_ids) if key in holdout_roots)
    fit = tuple(i for i in range(len(root_ids)) if i not in held)
    catalog = FormalFrameCatalog(frames, source, generation, field("remaining").long(), fit, held)
    if len(source) * (HOLD_TICKS + 1) >= 2**24:
        raise ValueError("Fixture cursor is not exactly representable in the engine's packed replay metadata")
    catalog.root_ids = root_ids
    catalog.moving = torch.linalg.vector_norm(vv.wrist_linear, dim=-1).amax(-1) >= .025
    catalog.moving |= torch.linalg.vector_norm(vv.tips, dim=-1).flatten(1).amax(-1) >= .04
    return catalog, m


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.overlay, args.out)
