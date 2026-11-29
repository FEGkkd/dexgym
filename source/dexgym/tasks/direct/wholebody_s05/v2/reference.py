"""Load two verified candidate windows for a diagnostic fit/holdout smoke."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from ...hand2_cube_supermimic.rotations import mv
from ..v1.learning.catalog import FrameCatalog, concatenate
from ..v1.rmb.build import MODEL_SHA
from ..v1.rmb.schema import TICK_NS
from ..v1.task.geometry import GeometryVelocity
from ..v1.task.observation import VelocityMask
from .task import CandidateTarget, DETAIL, DirectKinematics, feature_geometry


EPISODE_TICKS = 12
PINCH_APERTURE_MAX = .18
CALIBRATION = ("proxy_from_model_palm", "model_palm_from_hand", "hand_scale_m", "pair_scale_m")
GEOMETRY = ("wrist_xyz", "wrist_rotation", "local_landmark_xyz", "world_tip_xyz", "pinch_xyz", "cross_xyz",
            "relative_wrist_xyz", "relative_wrist_rotation", *DETAIL)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Selection:
    root: str
    partition: str
    row: int
    arrays: dict
    calibration: dict
    evidence: dict


class ManifestArrays:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.sha256 = sha256_file(self.path)
        self.manifest = json.loads(self.path.read_bytes())
        rows = self.manifest["partitions"]
        if not rows or len({row["key"] for row in rows}) != len(rows):
            raise ValueError(f"Expected unique partition entries at {self.path}")
        self.partitions = {row["key"]: row for row in rows}

    def array(self, key, name):
        entry = self.partitions[key]
        descriptor = entry["arrays"][name]
        path = (self.path.parent / entry["path"] / f"{name}.npy").resolve(strict=True)
        if not path.is_relative_to(self.path.parent) or sha256_file(path) != descriptor["sha256"]:
            raise ValueError(f"Candidate array identity changed for {key}/{name}")
        value = np.load(path, allow_pickle=False, mmap_mode="r")
        if (value.shape != tuple(descriptor["shape"]) or value.dtype != np.dtype(descriptor["dtype"])
                or len(value) != entry["rows"]):
            raise ValueError(f"Candidate array schema changed for {key}/{name}")
        return value


def select(bank_path, physical_path):
    bank, physical = ManifestArrays(bank_path), ManifestArrays(physical_path)
    root = bank.manifest["root"]
    split = bank.manifest["split"]
    if (bank.manifest.get("schema") != "s05.native_causal_rmb_candidate.v1"
            or physical.manifest.get("candidate_manifest_sha256") != bank.sha256
            or physical.manifest.get("schema") != "s05.sampled_physics_rmb_candidate.v1"
            or physical.manifest.get("scope") != "SAMPLED_SIMULATION_CANDIDATE"
            or physical.manifest.get("signed_model_sha256") != MODEL_SHA
            or bank.manifest.get("signed_model_sha256") != MODEL_SHA
            or physical.manifest.get("root") != root or physical.manifest.get("split") != split):
        raise ValueError("The physical screen does not identify the supplied candidate manifest")
    if physical.partitions.keys() != bank.partitions.keys():
        raise ValueError("Candidate and physical partition identity changed")
    candidates = []
    for key in bank.partitions:
        if any(bank.partitions[key][name] != physical.partitions[key][name]
               for name in ("path", "rows", "source_manifest_sha256")):
            raise ValueError(f"Candidate and physical partition lineage differ for {key}")
        tick = bank.array(key, "tick_ns")
        if not np.array_equal(tick, physical.array(key, "tick_ns")):
            raise ValueError(f"Candidate and physical clocks differ for {key}")
        if not len(tick):
            continue
        generation = bank.array(key, "generation")
        segment = physical.array(key, "physical_segment")
        allowed = (bank.array(key, "nominal_valid") & bank.array(key, "joint_valid")
                   & bank.array(key, "safety_permission") & bank.array(key, "start_active")
                   & physical.array(key, "physical_valid") & (segment > 0))
        for name in ("stream_valid", "human_wrist_xyz_mask", "human_wrist_rotation_mask", "human_world_tip_xyz_mask"):
            allowed &= bank.array(key, name).reshape(len(tick), -1).all(-1)
        contiguous = FrameCatalog._lengths(allowed, generation, tick)
        # Check the physical segment too, since the source generation can survive a physical failure.
        remaining = np.minimum(contiguous, FrameCatalog._lengths(allowed, segment, tick))
        resets = physical.array(key, "reset_boundary")
        starts = np.flatnonzero((remaining >= EPISODE_TICKS) & resets)
        if len(starts):
            start = int(starts[np.lexsort((starts, -remaining[starts]))[0]])
            candidates.append((-remaining[start], key, start, int(segment[start])))
    if not candidates:
        raise ValueError(f"{root} has no {EPISODE_TICKS}-tick contiguous physical window from an observed reset")
    _, key, start, segment = min(candidates)
    if (not np.array_equal(physical.array(key, "q_start")[start], bank.array(key, "q_nominal")[start])
            or np.any(physical.array(key, "qd_start")[start])):
        raise ValueError("Candidate reset pose and velocity disagree with its sampled Servo evidence")
    fields = ("tick_ns", "generation", "q_nominal", "qd_nominal", "q_nominal_mask", "qd_nominal_mask",
              "stream_valid", "stream_age_ns", "stream_age_mask", "human_pinch_active")
    velocities = ("wrist_linear_velocity", "wrist_angular_velocity", "world_tip_velocity")
    geom_fields = tuple(f"human_{name}{suffix}" for name in (*GEOMETRY, *velocities) for suffix in ("", "_mask"))
    optional = {"human_pinch_active"}
    arrays = {name: np.array(bank.array(key, name)[start:start + EPISODE_TICKS])
              for name in (*fields, *geom_fields)
              if name not in optional or name in bank.partitions[key]["arrays"]}
    # Keep an independent persisted FK witness to catch frame mismatches before optimizer steps.
    for name in ("wrist_xyz", "wrist_rotation", "local_landmark_xyz", "world_tip_xyz"):
        arrays[f"nominal_{name}"] = np.array(bank.array(key, f"nominal_{name}")[start:start + EPISODE_TICKS])
    calibration = {name: bank.manifest["calibration"][name] for name in CALIBRATION}
    return Selection(root, key, start, arrays, calibration,
                     {"root": root, "split": split, "partition": key, "row_start": start, "physical_segment": segment,
                      "tick_start_ns": int(arrays["tick_ns"][0]), "ticks": EPISODE_TICKS,
                      "source_manifest_sha256": bank.manifest["source_manifest_sha256"],
                      "sampled_reset_witness": True,
                      "candidate_manifest_sha256": bank.sha256, "physical_manifest_sha256": physical.sha256,
                      "screen_servo_signature_sha256": physical.manifest["servo_signature"]["sha256"]})


@torch.no_grad()
def pack_target(selection, kinematics, *, device, generation):
    arrays = selection.arrays

    def field(name):
        value = arrays[name]
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite candidate array {selection.partition}/{name}")
        return torch.as_tensor(value, device=device)

    direct = {}
    for name in GEOMETRY:
        direct[name] = field(f"human_{name}").float()
        direct[f"{name}_mask"] = field(f"human_{name}_mask").bool()
    human = feature_geometry(direct)
    q, qd = field("q_nominal").float(), field("qd_nominal").float()
    nominal = kinematics(q)
    for name, value in (("wrist_xyz", nominal.wrist), ("wrist_rotation", nominal.rotation),
                        ("local_landmark_xyz", nominal.local), ("world_tip_xyz", nominal.tips)):
        witness = field(f"nominal_{name}").float()
        if witness.shape != value.shape or not torch.allclose(witness, value, atol=2e-5, rtol=0.):
            raise ValueError(f"Nominal Torch FK differs from the persisted robot {name} witness")
    tick = field("tick_ns").long()
    ids = field("generation").long()
    previous = torch.arange(len(q), device=device).sub(1).clamp_min(0)
    adjacent = ((tick - tick[previous]) == TICK_NS) & (ids == ids[previous])
    mask = human.geometry_mask
    wrist_velocity = adjacent[:, None] & mask.wrist & mask.wrist[previous]
    wrist_velocity &= field("human_wrist_linear_velocity_mask").bool() & field("human_wrist_angular_velocity_mask").bool()
    tip_velocity = adjacent[:, None, None] & mask.tips & mask.tips[previous]
    tip_velocity &= field("human_world_tip_velocity_mask").bool()
    linear = field("human_wrist_linear_velocity").float()
    # The signed bank stores a local SO(3) increment. Feedback and reward use
    # world velocity, so rotate its axis with the current observed proxy pose.
    angular = mv(human.rotation, field("human_wrist_angular_velocity").float())
    tip_rate = field("human_world_tip_velocity").float()
    vel = GeometryVelocity(torch.where(wrist_velocity[..., None], linear, 0.),
                           torch.where(wrist_velocity[..., None], angular, 0.),
                           torch.where(tip_velocity[..., None], tip_rate, 0.))
    nominal_valid = torch.stack((field("q_nominal_mask").bool().all(-1),
                                 field("qd_nominal_mask").bool().all(-1) & adjacent), -1)
    qd = torch.where(nominal_valid[:, 1, None], qd, 0.)
    stream_valid = field("stream_valid").bool()
    permitted = nominal_valid[:, 0] & stream_valid.all(-1) & mask.wrist.all(-1) & mask.tips.flatten(1).all(-1)
    if not permitted.all():
        raise ValueError("Physical selection lacks complete current causal wrist and fingertip intent")
    active = (field("human_pinch_active").bool() if "human_pinch_active" in arrays
              else human.detail.pinch_aperture <= PINCH_APERTURE_MAX)
    return CandidateTarget(q, qd, nominal_valid, human, vel, mask, VelocityMask(wrist_velocity, tip_velocity),
                           stream_valid, field("stream_age_ns").float() * 1e-9, field("stream_age_mask").bool(),
                           permitted, active & mask.pinch, torch.full_like(tick, generation), tick, nominal)


def make_catalog(fit, holdout, kinematics: DirectKinematics, device):
    if (fit.root == holdout.root or fit.calibration != holdout.calibration
            or fit.evidence["source_manifest_sha256"] == holdout.evidence["source_manifest_sha256"]
            or any(item.evidence["split"] != "Train" for item in (fit, holdout))):
        raise ValueError("Candidate smoke needs independent Train roots under one geometry calibration")
    frames = concatenate([pack_target(item, kinematics, device=device, generation=index)
                          for index, item in enumerate((fit, holdout))])
    roles = torch.arange(2, device=device).repeat_interleave(EPISODE_TICKS)
    remaining = torch.arange(EPISODE_TICKS, 0, -1, device=device).repeat(2)
    catalog = FrameCatalog(frames, roles, roles, remaining, (0,), (1,))
    # The exact checked span is fixed per lane. Every startup uses documented
    # legal named q, zero qd and a freshly initialized Servo state.
    catalog.fit_pool = torch.zeros(1, dtype=torch.long, device=device)
    catalog.holdout_pool = torch.full_like(catalog.fit_pool, EPISODE_TICKS)
    return catalog
