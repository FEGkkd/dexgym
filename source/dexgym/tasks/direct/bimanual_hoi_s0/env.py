"""Single-reference physical task with terminal observations kept before reset."""

from functools import cached_property
from dataclasses import dataclass, replace
from pathlib import Path
import math
import os

import numpy as np
import torch

from .arm_speed import arm_speed_cost
from .assets import REMOTE_CONTROL_ASSET_ID, load_object_asset, load_remote_control_asset
from .episode_cap import EpisodeCap
from .domain import apply_hand_gaps
from .mdp import (
    FINGER_STOP, HAND_BRANCHES, HAND_ROLE_AHEAD, ROLE_CREDIT,
    GOAL_PREVIEW, WRIST_OBS, ActionScales, Command, GradedPenetrationTerminationConfig, RewardConfig, TerminationConfig, TrackingGoal,
    advance, commit_history, decode_action, finger_stop, goals_ahead, held, next_goal_index, object_errors, observation, reset_history,
    reset_progress, reward,
)
from .physics.contract import Layout
from .reference.loader import Reference
from .sim_batch import NativeBatch, WarpBatch


REFERENCE_PATH = Path("data/hoi/processed/remote_control_0820_take01/reference.npz")
ASSET_ID = "remote_control-a40d7079b9ab"


class CommandInfeasible(RuntimeError):
    """A proposed command cannot be issued within the validated motion envelope."""


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int = 64
    device: str = "cuda:0"
    horizon: int = 50
    gravity: float = 1.
    seed: int = 49
    contacts_per_world: int = 256
    constraints_per_world: int = 768
    capture_physics: bool = True
    drop_distance_m: float = .15
    wrist_release_radius_m: float = .20
    action: ActionScales = ActionScales()
    reward: RewardConfig = RewardConfig()
    termination: TerminationConfig = TerminationConfig()
    full_reference_episode: bool = False


@dataclass(frozen=True)
class EnvStep:
    observation: torch.Tensor
    terminal_observation: torch.Tensor
    state: object
    goal: TrackingGoal
    reward: object
    contacts: object
    action: object
    transition: object
    error: tuple
    dropped: torch.Tensor


_ENGAGEMENT = {}  # hand engagement of a reference, by its hash and length


class TrackingEnv:
    """Actions issued at k track k+1. A physics step consumes ten 2 ms solves."""

    def __init__(self, config=EnvConfig(), *, reference_path=REFERENCE_PATH, reference=None,
                 qualified_frames=None, model=None):
        self.config = config
        self.device = torch.device(config.device)
        self.num_envs = config.num_envs
        asset_id = ASSET_ID if reference is None else reference.object_asset_id
        asset = (load_remote_control_asset(asset_id) if asset_id == REMOTE_CONTROL_ASSET_ID
                 else load_object_asset(asset_id))
        if model is None:
            model = asset.load_model()
        model = apply_hand_gaps(model, Layout)
        self.model = model
        self.batch = (NativeBatch(model, self.num_envs) if self.device.type == "cpu" else
                      WarpBatch(model, self.num_envs, self.device, contacts_per_world=config.contacts_per_world,
                                constraints_per_world=config.constraints_per_world, capture_physics=config.capture_physics))
        layout = self.batch.layout
        joint_names = tuple(model.joint(int(joint)).name for joint in layout.joint_ids)
        self.reference = Reference.load(reference_path, model_joint_names=joint_names) if reference is None else reference
        if (self.reference.object_asset_id != asset.tracks_reference_asset_id or self.reference.joint_names != joint_names
                or len(layout.object_geom_ids) != asset.collision_geom_count):
            raise ValueError("Reference and scene must agree on the object asset and named joint order")
        self.num_states = self.reference.num_states
        self.orientation_relaxation = None
        self.contact_schedule = None
        self.finger_contact = None
        self.loaded_contact = None  # LoadedContactBonus: training only, DEXGYM_LOADED_CONTACT
        self.table_support = None  # TableSupport: reset disturbances of an object that rests on the table
        self.hand_engagement = None  # HandEngagement: which hand works on the object at each reference frame
        # Optional training-only (position_m, rotation_rad, probability) object pose noise at reset.
        self.contact_transfer = None
        self.reset_object_noise = None
        self.static_starts = None  # probability that a reset at a nonzero frame starts at rest (training only)
        # Optional training-only (probability per control, max linear m/s, max angular rad/s) object velocity kicks:
        # short slips added to the object velocity before a control's physics (Warp batches only).
        self.object_kicks = None
        # Training-only execution errors (teacher robustness), per episode: with DEXGYM_COMMAND_DELAY_PROB the
        # finger and the wrist commands each arrive 0..DEXGYM_COMMAND_DELAY_MAX controls late (default 1: always
        # exactly one); DEXGYM_ARM_CALIBRATION="MM,DEG" moves the right wrist command by a fixed rigid error of the
        # right arm base (rotation about DEXGYM_ARM_CALIBRATION_PIVOT, the right base in the reference frame).
        self.command_delay = float(os.environ.get("DEXGYM_COMMAND_DELAY_PROB", 0.))
        self.command_delay_max = int(os.environ.get("DEXGYM_COMMAND_DELAY_MAX", 1))
        calibration = os.environ.get("DEXGYM_ARM_CALIBRATION")
        self.arm_calibration = tuple(float(x) for x in calibration.split(",")) if calibration else None
        pivot = os.environ.get("DEXGYM_ARM_CALIBRATION_PIVOT")
        self.calibration_pivot = (torch.tensor([float(x) for x in pivot.split(",")], device=self.device)
                                  if pivot else None)
        self.execution = None
        self.command_queue = None
        # Training-only takeover starts: DEXGYM_RESET_RIGID="DEG,MM,PROB,FIRST,LAST" turns both wrists and the cube
        # rigidly about the cube centre (angle uniform up to DEG, shift up to MM) at a reset in frames FIRST..LAST,
        # at rest, so the policy learns to bring a whole grasp back that drifted off the reference (a student state).
        # Training-only in-hand slips: DEXGYM_SLIP="FIRST,LAST,PROB,RAD_S,CONTROLS" starts, with probability PROB per
        # control while the cursor is in FIRST..LAST, a slip that adds up to RAD_S of cube angular velocity about
        # one random axis at every control for CONTROLS controls (the cube turns in the grasp, like a student drift).
        slip = os.environ.get("DEXGYM_SLIP")
        self.slip = tuple(float(x) for x in slip.split(",")) if slip else None
        self.slip_left = self.slip_spin = None
        # Training-only sustained pushes: DEXGYM_OBJECT_PUSH="PROB,FORCE_N,TORQUE_NM,MIN,MAX" starts, with probability
        # PROB per control, a constant world-frame force (random direction, uniform up to FORCE_N) together with a
        # torque (up to TORQUE_NM) on the object that lasts MIN..MAX controls: someone leans on or twists the object.
        push = os.environ.get("DEXGYM_OBJECT_PUSH")
        self.object_push = tuple(float(x) for x in push.split(",")) if push else None
        self.push_left = self.push_wrench = None
        # Training-only student states: DEXGYM_RESET_BANK=bank.npz (scripts/.../student_bank.py) with
        # DEXGYM_RESET_BANK_PROB starts that fraction of resets from a recorded student state (frame, fingers, wrists,
        # cube and their rates), so the teacher learns to take over wherever a student drifted.
        bank = os.environ.get("DEXGYM_RESET_BANK")
        self.reset_bank, self.reset_bank_probability = None, float(os.environ.get("DEXGYM_RESET_BANK_PROB", 0.))
        if bank:
            z = np.load(bank)
            self.reset_bank = {k: torch.as_tensor(z[k], device=self.device) for k in (
                "frame", "q", "qd", "wrist", "wrist_twist", "obj", "obj_twist")}
            self.reset_bank["frame"] = self.reset_bank["frame"].long()
        rigid = os.environ.get("DEXGYM_RESET_RIGID")
        self.reset_rigid = tuple(float(x) for x in rigid.split(",")) if rigid else None
        # DEXGYM_DISTURBANCE_RAMP=1: the training disturbances (command delay, arm calibration, rigid resets, object
        # kicks, reset object noise, ground-truth object delay) follow the sensing curriculum (--robustness-ramp):
        # their probabilities (pushes included; calibration: magnitude) are multiplied by the current perception scale.
        self.disturbance_ramp = os.environ.get("DEXGYM_DISTURBANCE_RAMP", "0") == "1"
        # Optional training-only (weight, sigma_rad) wide-kernel object rotation bonus for recovery.
        self.rotation_recovery = None
        self.position_precision = None  # (weight, sigma_m) narrow object-position bonus (training-only, from M2)
        self.world_level = None  # (num_envs,) disturbance level of each running episode (competence controller)
        self.rotation_precision = None  # (weight, sigma_rad) narrow object-rotation bonus (training-only, from M2)
        # Optional training-only (weight, sigma rad/s per control, sigma m/s per control) object acceleration term.
        self.object_smoothness = None
        self.inhand_smoothness = None
        self.abd_penalty = None
        # Optional training-only (qualified start frames, probability) reset focus.
        self.reset_focus = None
        self.assistance_scale = None
        self.applied_training_wrench = None
        # Optional training-only sensing model (perception.Perception) and its per-world running state.
        self._perception = None
        self.perception_state = None
        # Optional training-only per-world physics randomization (domain.DomainRandomization).
        self.domain = None
        self.sent_command = None
        self.qualified = self._qualified_frames(qualified_frames)
        self.rng = torch.Generator(device=self.device).manual_seed(config.seed)
        self.lower = torch.tensor(layout.lower, dtype=torch.float32, device=self.device)
        self.upper = torch.tensor(layout.upper, dtype=torch.float32, device=self.device)
        self.ref = {name: torch.as_tensor(np.array(getattr(self.reference, name), copy=True),
                                         device=self.device, dtype=torch.float32)
                    for name in ("q_ref", "qd_ref", "wrist_pose_ref", "wrist_twist_ref", "object_pose_ref",
                                 "object_twist_ref", "hand_points_ref")}
        squeeze = getattr(self.reference, "finger_squeeze", None)
        if squeeze is not None:
            self.ref["finger_squeeze"] = torch.as_tensor(np.array(squeeze, copy=True), device=self.device, dtype=torch.float32)
        # A clocked reference records the signed rate that produced each frame; a plain one moves at rate 1.
        rate = getattr(self.reference, "command_rate", None)
        self.ref["command_rate"] = (torch.ones(self.num_states, device=self.device) if rate is None else
                                    torch.as_tensor(np.array(rate, copy=True), device=self.device, dtype=torch.float32))
        self.arm_speed = arm_speed_cost(self.ref["wrist_pose_ref"])  # DEXGYM_ARM_SPEED (training only), None without it
        if HAND_BRANCHES:
            self.ref["hand_role"] = self._hand_roles()
        if ROLE_CREDIT:
            from .hand_engagement import object_credit

            self._hand_roles()
            self.ref["object_credit"] = object_credit(_ENGAGEMENT[self.reference.sha256, self.num_states]).to(self.device)
        # A command-sequence pool concatenates independent references; every episode ends at its segment's end.
        ends = getattr(self.reference, "segment_end", None)
        self.segment_stop = None
        if ends is not None:
            ends = np.asarray(ends, dtype=np.int64)
            if ends.shape != (self.num_states,) or np.any(ends < np.arange(self.num_states)):
                raise ValueError("Each frame's segment end must lie at or after the frame")
            self.segment_stop = torch.as_tensor(ends + 1, device=self.device)
        self.progress = None
        self.history = None
        self._state = None
        self.cycles = 0
        self.fused = None  # fused_step.StepParts: the same step with its tensor arithmetic compiled
        self.reset_sampler = None
        self.episode_cap = EpisodeCap.from_environment(self.num_envs, self.device)  # training only, see episode_cap.py
        self.set_curriculum(config.horizon, config.gravity)

    def _hand_roles(self):
        """(frames, horizons, 2): engagement of each hand with the object now and HAND_ROLE_AHEAD controls later."""
        from .hand_engagement import HandEngagement

        key = self.reference.sha256, self.num_states
        if key not in _ENGAGEMENT:  # the same on every device, and the evaluation opens one environment per case
            with self.batch.stream():
                _ENGAGEMENT[key] = HandEngagement(self.hand_object_geometry, self.reference, self.device).weight.cpu()
        frames = torch.arange(self.num_states)
        ahead = torch.stack([(frames + k).clamp_max(self.num_states - 1) for k in HAND_ROLE_AHEAD], dim=1)
        return _ENGAGEMENT[key][ahead].to(self.device)

    def limit(self, cursor):
        """Exclusive end of the reference segment that holds each cursor (the reference length if unsegmented)."""
        if self.segment_stop is None:
            return self.num_states
        return self.segment_stop[cursor]

    @property
    def segment_starts(self):
        if self.segment_stop is None:
            return np.zeros(1, dtype=np.int64)
        stops = self.segment_stop.cpu().numpy()
        return np.unique(np.concatenate(([0], stops[stops < self.num_states])))

    def privileged_domain(self):
        """Teacher observation: this episode's (friction, mass, kp, damping) factors, or nominal ones."""
        return None if self.domain is None or self.domain.factors is None else self.domain.factors

    def _qualified_frames(self, provided):
        geometry = (self.reference.native_geometry_peak_depth_m <= .002).all(axis=-1)
        if provided is None:
            return np.flatnonzero(geometry)
        array = np.asarray(provided)
        if array.ndim != 1 or array.dtype.kind not in "iu" or len(array) == 0:
            raise ValueError("Expected a nonempty list of qualified reference indices")
        if (array.min() < 0 or array.max() >= len(geometry) or not geometry[array].all()
                or len(np.unique(array)) != len(array)):
            raise ValueError("Invalid, duplicate, or geometry-rejected RSI frame")
        return array

    @property
    def perception(self):
        return self._perception

    @perception.setter
    def perception(self, value):
        # The sensing model rebuilds the hand landmarks from measured joints with the task's own kinematics.
        if value is not None and value.config.landmarks_from_measured:
            value.landmarks = self.hand_object_geometry.landmarks
        self._perception = value

    @cached_property
    def hand_object_geometry(self):
        from .supermimic.geometry import HandObjectGeometry
        from .supermimic.mesh_distance import MeshSignedDistance

        with self.batch.stream():
            distance = (None if self.reference.object_asset_id == "cube1"
                        else MeshSignedDistance(self.batch.surface))
            return HandObjectGeometry(self.model, mesh_distance=distance).to(self.device)

    def set_curriculum(self, horizon, gravity):
        if not 1 <= horizon <= self.num_states - 1 or not 0 <= gravity <= 1:
            raise ValueError("Curriculum must preserve the source rate and use gravity in [0,1]g")
        if self.config.full_reference_episode and (horizon != self.num_states - 1 or gravity != 1.):
            raise ValueError("Full-reference episodes require the full control count and normal gravity")
        minimum_remaining = 1 if self.config.full_reference_episode else horizon
        starts = self.qualified[self.qualified + minimum_remaining < self.num_states]
        if self.segment_stop is not None:
            stops = self.segment_stop.cpu().numpy()
            starts = starts[starts + minimum_remaining < stops[starts]]
        if not len(starts):
            raise ValueError(f"No qualified initial state for horizon {horizon}")
        self.config = replace(self.config, horizon=horizon, gravity=gravity)
        self.starts = torch.as_tensor(starts, dtype=torch.long, device=self.device)
        with self.batch.stream():
            self.batch.set_gravity(gravity)

    def _goal(self, indices, hold=None, progress=None):
        d = self.ref
        twist = d["object_twist_ref"][indices]
        if hold is not None:  # start hold: the goal is the start frame at rest
            twist = torch.where(hold[:, None], 0., twist)
        preview = None
        if GOAL_PREVIEW:
            # Goal frames +2..+P: inside the goal's reference segment; a held goal previews its start frame.
            stop = self.limit(indices)  # an int, or a per-world tensor for a segmented reference (CUDA-graph safe)
            ahead = torch.arange(1, GOAL_PREVIEW, device=indices.device)
            future = indices[:, None] + ahead
            future = future.clamp(max=stop - 1) if isinstance(stop, int) else torch.minimum(future, stop[:, None] - 1)
            if hold is not None:
                future = torch.where(hold[:, None], indices[:, None], future)
            preview = (d["q_ref"][future], d["wrist_pose_ref"][future], d["object_pose_ref"][future])
        if WRIST_OBS and progress is not None:  # the goals an observation needs; decoding and reward use the next one
            future = goals_ahead(progress, self.limit(progress.cursor))
            preview = (d["q_ref"][future], d["wrist_pose_ref"][future], d["object_pose_ref"][future])
        return TrackingGoal(d["q_ref"][indices], d["wrist_pose_ref"][indices], d["object_pose_ref"][indices],
                            twist, d["hand_points_ref"][indices], d["command_rate"][indices], preview,
                            d["finger_squeeze"][indices] if "finger_squeeze" in d else None,
                            d["hand_role"][indices] if "hand_role" in d else None)

    def _reset(self, mask, frames):
        if frames is None:
            frames = (self.reset_sampler.sample(mask) if self.reset_sampler is not None else
                      self.starts[torch.randint(len(self.starts), (self.num_envs,),
                                                generator=self.rng, device=self.device)])
        if self.reset_focus is not None:
            # Training-only: redirect a fraction of resets to qualified starts inside one phase window.
            focus, probability = self.reset_focus
            pick = focus[torch.randint(len(focus), (self.num_envs,), generator=self.rng, device=self.device)]
            chosen = torch.rand(self.num_envs, generator=self.rng, device=self.device) < probability
            frames = torch.where(chosen, pick, frames)
        if self.episode_cap is not None and self.reset_sampler is not None:
            self.episode_cap.begin(mask, frames, self.rng)
        if self.reset_sampler is not None:
            self.reset_sampler.clear_contact(mask)
            if hasattr(self.reset_sampler, "begin"):
                self.reset_sampler.begin(mask, frames)
            competence = self.reset_sampler.competence if hasattr(self.reset_sampler, "competence") else None
            if competence is not None and competence.config.phase_levels and self.perception is not None:
                level, arm = competence.episode_levels(frames)
                self.world_level = level if self.world_level is None else torch.where(mask, level, self.world_level)
                # Read by perception.reset for the masked worlds only.
                self.perception.scale, self.perception.arm_scale = level, arm
        d = self.ref
        fields = [d[key][frames] for key in (
            "q_ref", "qd_ref", "wrist_pose_ref", "wrist_twist_ref", "object_pose_ref", "object_twist_ref")]
        if self.contact_transfer is not None:
            cfg = self.contact_transfer
            fields = cfg.reset_fields(fields, frames, self.rng)
            start = self._perturbed_object_pose(fields[4], (
                cfg.start_translation_m, np.radians(cfg.start_rotation_deg), cfg.start_noise_probability), frames=frames)
            other = self._perturbed_object_pose(fields[4], frames=frames) if self.reset_object_noise is not None else fields[4]
            fields[4] = torch.where((frames == 0)[:, None], start, other)
        elif self.reset_object_noise is not None:
            fields[4] = self._perturbed_object_pose(fields[4], frames=frames)
        if self.reset_rigid is not None:
            fields = self._rigid_excursion(fields, frames)
        if self.reset_bank is not None and self.reset_bank_probability > 0:
            frames, fields = self._bank_states(frames, fields)
        if self.static_starts is not None:
            sample = torch.rand(frames.shape, generator=self.rng, device=self.device)
            rest = (frames != 0) & (sample < self.static_starts)
            for key in (1, 3, 5):  # finger, wrist and object velocities
                x = fields[key]
                fields[key] = torch.where(rest.view(-1, *([1] * (x.ndim - 1))), 0., x)
        if self.domain is not None:
            self.domain.reset(self, mask, frames)
        self._sample_execution(mask)
        if self.slip_left is not None:
            self.slip_left = torch.where(mask, 0, self.slip_left)
        if self.push_left is not None:
            self.push_left = torch.where(mask, 0, self.push_left)
        self.batch.reset(mask, *fields)
        self._state = self.batch.state()
        if self.perception is not None:
            seeds = torch.randint(1 << 24, (self.num_envs,), generator=self.rng, device=self.device)
            self.perception_state = self.perception.reset(
                self.perception_state, mask, seeds, self._state, self.perception_state)
        if self.progress is None:
            self.progress = reset_progress(
                frames, graded_penetration=isinstance(self.config.termination, GradedPenetrationTerminationConfig),
            )
            self.history = reset_history(self._state)
        else:
            self.progress = reset_progress(frames, self.progress, mask)
            self.history = reset_history(self._state, self.history, mask)
        return self._observation()

    def _bank_states(self, frames, fields):
        b = self.reset_bank
        if "qualified" not in b:  # keep bank states whose frame is a qualified start
            allowed = torch.zeros(int(self.ref["q_ref"].shape[0]), dtype=torch.bool, device=self.device)
            allowed[self.starts.long()] = True
            ok = allowed[b["frame"].clamp(0, len(allowed) - 1)]
            for k in list(b):
                b[k] = b[k][ok]
            b["qualified"] = True
        n = frames.shape[0]
        chosen = torch.rand(n, generator=self.rng, device=self.device) < self.reset_bank_probability
        pick = torch.randint(len(b["frame"]), (n,), generator=self.rng, device=self.device)
        frames = torch.where(chosen, b["frame"][pick], frames)
        fields = list(fields)
        for i, k in enumerate(("q", "qd", "wrist", "wrist_twist", "obj", "obj_twist")):
            x = fields[i]
            fields[i] = torch.where(chosen.view(-1, *([1] * (x.ndim - 1))), b[k][pick].to(x.dtype), x)
        return frames, fields

    def _disturbance_scale(self):
        if not self.disturbance_ramp or self.perception is None:
            return 1.
        if self.world_level is not None:  # per-episode level of the competence controller
            return self.world_level
        return float(self.perception.scale)

    def _rigid_excursion(self, fields, frames):
        degrees, millimetres, probability, first, last = self.reset_rigid
        probability = probability * self._disturbance_scale()
        n = frames.shape[0]
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        normal = lambda *shape: torch.randn(*shape, generator=self.rng, device=self.device)
        chosen = (frames >= first) & (frames <= last) & (uniform(n) < probability)
        axis = torch.nn.functional.normalize(normal(n, 3), dim=-1)
        angle = uniform(n, 1) * math.radians(degrees)
        direction = torch.nn.functional.normalize(normal(n, 3), dim=-1)
        if self.table_support is not None:
            resting = self.table_support.resting[frames]
            direction, axis = self.table_support.direction(direction, resting), self.table_support.axis(axis, resting)
        shift = direction * uniform(n, 1) * millimetres * 1e-3
        turn = torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2)), dim=-1)  # XYZW

        def spin(q, r):  # r * q for XYZW quaternions
            x1, y1, z1, w1 = r.unbind(-1)
            x2, y2, z2, w2 = q.unbind(-1)
            return torch.stack((w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2), dim=-1)

        def about(points, centre):  # Rodrigues rotation of points (n, ..., 3) about centre (n, 3)
            shape = (n,) + (1,) * (points.ndim - 2) + (3,)
            k, a, c = axis.view(shape), angle.view(shape[:-1] + (1,)), centre.view(shape)
            v = points - c
            return (c + v * a.cos() + torch.cross(k.expand_as(v), v, dim=-1) * a.sin()
                    + k * (k * v).sum(-1, keepdim=True) * (1 - a.cos()) + shift.view(shape))

        wrist, cube = fields[2], fields[4]
        centre = cube[:, :3]
        moved_cube = torch.cat((about(cube[:, :3], centre), spin(cube[:, 3:], turn)), dim=-1)
        moved_wrist = torch.cat((about(wrist[..., :3], centre), spin(wrist[..., 3:], turn[:, None].expand(-1, wrist.shape[1], -1))), dim=-1)
        if self.table_support is not None:
            lift = self.table_support.lift(moved_cube, self.table_support.lowest_ref[frames])
            moved_cube[:, 2] += lift
            moved_wrist[..., 2] += lift[:, None]
        fields = list(fields)
        fields[4] = torch.where(chosen[:, None], moved_cube, cube)
        fields[2] = torch.where(chosen[:, None, None], moved_wrist, wrist)
        for key in (1, 3, 5):  # at rest
            x = fields[key]
            fields[key] = torch.where(chosen.view(-1, *([1] * (x.ndim - 1))), 0., x)
        return fields

    def _sample_execution(self, mask):
        if not self.command_delay and self.arm_calibration is None:
            return
        n = self.num_envs
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        normal = lambda *shape: torch.randn(*shape, generator=self.rng, device=self.device)
        mm, deg = self.arm_calibration or (0., 0.)
        ramp = self._disturbance_scale()
        size = ramp[:, None] if isinstance(ramp, torch.Tensor) else ramp
        delayed = uniform(n) < self.command_delay * ramp
        if self.command_delay_max <= 1:
            finger_delay = wrist_delay = delayed.long()
        else:
            draw = lambda: torch.randint(self.command_delay_max + 1, (n,), generator=self.rng, device=self.device)
            finger_delay, wrist_delay = torch.where(delayed, draw(), 0), torch.where(delayed, draw(), 0)
        fresh = dict(
            finger_delay=finger_delay, wrist_delay=wrist_delay, refill=torch.ones(n, dtype=torch.bool, device=self.device),
            offset=torch.nn.functional.normalize(normal(n, 3), dim=-1) * uniform(n, 1) * size * mm * 1e-3,
            turn=torch.nn.functional.normalize(normal(n, 3), dim=-1) * uniform(n, 1) * size * math.radians(deg))
        if self.execution is None:
            self.execution = fresh
        else:
            for key, value in fresh.items():
                old = self.execution[key]
                self.execution[key] = torch.where(mask.view(-1, *([1] * (old.ndim - 1))), value, old)

    def _executed(self, sent, previous):
        """The command the robot executes under this episode's execution errors (training only)."""
        if not self.command_delay and self.arm_calibration is None:
            return sent
        if self.execution is None:  # restored simulator: draw for every world
            self._sample_execution(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        e = self.execution
        depth = max(self.command_delay_max, 1) + 1
        if self.command_queue is None:
            self.command_queue = [previous.finger_q[None].repeat(depth, 1, 1), previous.wrist_pose[None].repeat(depth, 1, 1, 1)]
        fq, wq = self.command_queue
        refill = e["refill"]  # new episodes start with a queue of the reset hold command
        fq.copy_(torch.where(refill[None, :, None], previous.finger_q[None], fq))
        wq.copy_(torch.where(refill[None, :, None, None], previous.wrist_pose[None], wq))
        e["refill"] = torch.zeros_like(refill)
        fq.copy_(torch.cat((sent.finger_q[None], fq[:-1])))
        wq.copy_(torch.cat((sent.wrist_pose[None], wq[:-1])))
        worlds = torch.arange(self.num_envs, device=self.device)
        finger, wrist = fq[e["finger_delay"], worlds], wq[e["wrist_delay"], worlds]
        if self.arm_calibration is not None:
            from .perception import _rotated

            position = wrist[:, 1, :3]
            if self.calibration_pivot is not None:  # Rodrigues rotation of the wrist about the right base
                turn, arm = e["turn"], position - self.calibration_pivot
                angle = turn.norm(dim=-1, keepdim=True)
                axis = turn / angle.clamp_min(1e-9)
                position = (self.calibration_pivot + arm * angle.cos() + torch.cross(axis, arm, dim=-1) * angle.sin()
                            + axis * (axis * arm).sum(-1, keepdim=True) * (1 - angle.cos()))
            right = torch.cat((position + e["offset"], _rotated(e["turn"], wrist[:, 1, 3:])), dim=-1)
            wrist = torch.stack((wrist[:, 0], right), dim=1)
        return Command(finger, wrist)

    def _slip_object(self, cursor):
        first, last, probability, rad_s, controls = self.slip
        n = self.num_envs
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        if self.slip_left is None:
            self.slip_left = torch.zeros(n, dtype=torch.long, device=self.device)
            self.slip_spin = torch.zeros(n, 3, device=self.device)
        start = (self.slip_left == 0) & (cursor >= first) & (cursor <= last) & (uniform(n) < probability)
        axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=self.rng, device=self.device), dim=-1)
        self.slip_spin = torch.where(start[:, None], axis * uniform(n, 1) * rad_s, self.slip_spin)
        self.slip_left = torch.where(start, int(controls), self.slip_left)
        active = (self.slip_left > 0)[:, None]
        columns = self.batch._object_qvel
        self.batch.qvel[:, columns] += torch.where(active, torch.cat((torch.zeros_like(self.slip_spin), self.slip_spin), -1), 0.)
        self.slip_left = (self.slip_left - 1).clamp_min(0)

    def _push_object(self):
        """Training-only sustained pushes and twists: a constant random wrench on the object for several controls."""
        probability, force, torque, shortest, longest = self.object_push
        probability = probability * self._disturbance_scale()
        n = self.num_envs
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        direction = lambda: torch.nn.functional.normalize(
            torch.randn(n, 3, generator=self.rng, device=self.device), dim=-1)
        if self.push_left is None:
            self.push_left = torch.zeros(n, dtype=torch.long, device=self.device)
            self.push_wrench = torch.zeros(n, 6, device=self.device)
        start = (self.push_left == 0) & (uniform(n) < probability)
        fresh = torch.cat((direction() * uniform(n, 1) * force, direction() * uniform(n, 1) * torque), dim=-1)
        length = torch.randint(int(shortest), int(longest) + 1, (n,), generator=self.rng, device=self.device)
        self.push_wrench = torch.where(start[:, None], fresh, self.push_wrench)
        self.push_left = torch.where(start, length, self.push_left)
        self.batch.training_object_wrench.copy_(torch.where((self.push_left > 0)[:, None], self.push_wrench, 0.))
        self.unmodelled = self.unmodelled | (self.push_left > 0)
        self.push_left = (self.push_left - 1).clamp_min(0)

    def _kick_object(self):
        """Training-only slips: add a random linear and angular velocity to the object of some worlds."""
        probability, linear, angular = self.object_kicks
        probability = probability * self._disturbance_scale()
        n = self.num_envs
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        normal = lambda *shape: torch.randn(*shape, generator=self.rng, device=self.device)
        hit = (uniform(n) < probability)[:, None]
        delta = torch.cat((torch.nn.functional.normalize(normal(n, 3), dim=-1) * uniform(n, 1) * linear,
                           torch.nn.functional.normalize(normal(n, 3), dim=-1) * uniform(n, 1) * angular), dim=-1)
        columns = self.batch._object_qvel
        self.batch.qvel[:, columns] += torch.where(hit, delta, 0.)
        self.unmodelled = self.unmodelled | hit[:, 0]

    def _perturbed_object_pose(self, pose, noise=None, frames=None):
        """Uniform-magnitude random translation and rotation of the reset object pose (XYZW)."""
        position_m, rotation_rad, probability = self.reset_object_noise if noise is None else noise
        if noise is None:
            probability = probability * self._disturbance_scale()
        n = pose.shape[0]
        uniform = lambda *shape: torch.rand(*shape, generator=self.rng, device=self.device)
        normal = lambda *shape: torch.randn(*shape, generator=self.rng, device=self.device)
        selected = (uniform(n) < probability)[:, None]
        direction = torch.nn.functional.normalize(normal(n, 3), dim=-1)
        axis = torch.nn.functional.normalize(normal(n, 3), dim=-1)
        if self.table_support is not None:
            resting = self.table_support.resting[frames]
            direction, axis = self.table_support.direction(direction, resting), self.table_support.axis(axis, resting)
        angle = uniform(n, 1) * rotation_rad
        dq = torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2)), dim=-1)
        q = pose[:, 3:]
        x1, y1, z1, w1 = dq.unbind(-1)
        x2, y2, z2, w2 = q.unbind(-1)
        rotated = torch.stack((w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                               w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2), dim=-1)
        moved = torch.cat((pose[:, :3] + direction * uniform(n, 1) * position_m, rotated), dim=-1)
        if self.table_support is not None:
            moved[:, 2] += self.table_support.lift(moved, self.table_support.lowest_ref[frames])
        return torch.where(selected, moved, pose)

    def reset(self, frames=None, mask=None):
        if mask is not None and self.progress is None:
            raise RuntimeError("Initialize all worlds before a partial reset")
        mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if mask is None else torch.as_tensor(
            mask, dtype=torch.bool, device=self.device)
        if mask.shape != (self.num_envs,):
            raise ValueError("Reset mask must have one entry per world")
        if frames is not None:
            frames = torch.as_tensor(frames, dtype=torch.long, device=self.device).expand(self.num_envs)
            if not bool(torch.isin(frames[mask], self.starts).all()):
                raise ValueError("Reset indices must be qualified for the current horizon")
        with self.batch.stream():
            return self._reset(mask, frames)

    def _observation(self):
        observe = self._part_observe if self.fused is None else self.fused.observe
        return observe(self._state, self.perception_state if self.perception is not None else None, self.progress, self.history,
                       self.batch.gravity(), self.privileged_domain())

    # The tensor arithmetic of a step, as functions of their arguments only: fused_step.py compiles them.

    def _part_observe(self, state, perception_state, progress, history, gravity, domain):
        if perception_state is not None:
            state = self.perception.perceive(state, perception_state, progress.steps)
        return observation(state, self._goal(next_goal_index(progress, self.limit(progress.cursor)), held(progress), progress),
                           history, gravity, domain=domain)

    def _part_decode(self, actions, progress, history):
        goal = self._goal(next_goal_index(progress, self.limit(progress.cursor)), held(progress))
        return goal, decode_action(actions, goal, history, self.lower, self.upper, self.config.action, progress=progress)

    def _part_carry_out(self, perception_state, sent, state):
        return Command(self.perception.hand_command(perception_state, sent.finger_q),
                       self.perception.sent_wrist(perception_state, state.wrist_pose, sent.wrist_pose, tracking=state))

    def _part_remember(self, perception_state, solved, steps, issued):
        return self.perception.advance(perception_state, solved, steps, issued.finger_q, issued.wrist_pose)

    def _part_judge(self, actions, decoded, goal, progress, history, prior_state, solved, contacts, perception_state):
        limit = self.limit(progress.cursor)
        rejected = decoded.command_infeasible
        distance = torch.linalg.vector_norm(solved.object_pose[:, None, :3] - solved.wrist_pose[..., :3], dim=-1)
        downward = goal.object_pose[:, 2] - solved.object_pose[:, 2]
        dropped = (downward > self.config.drop_distance_m) & (distance > self.config.wrist_release_radius_m).all(-1)
        scores = reward(solved, goal, contacts, decoded, history, self.config.reward,
                        termination_config=self.config.termination,
                        contact_guidance=self.contact_guidance(solved, next_goal_index(progress, limit),
                                                              previous=prior_state,
                                                              issued_finger=decoded.issued.finger_q),
                        hand_engagement=self.engagement_at(next_goal_index(progress, limit)))
        if FINGER_STOP is not None:
            zero = None if perception_state is None else self.perception.finger_zero(perception_state)
            stopped, cost = finger_stop(decoded.issued.finger_q, solved.finger_q, prior_state.finger_q, zero)
            dropped, scores = dropped | stopped, replace(scores, total=scores.total - cost)
        if self.arm_speed is not None:
            scores = replace(scores, total=scores.total - self.arm_speed(
                decoded.issued_wrist_twist, next_goal_index(progress, limit)))
        if self.loaded_contact is not None:
            zero = None if perception_state is None else self.perception.finger_zero(perception_state)
            scores = replace(scores, total=scores.total + self.loaded_contact(
                solved, decoded.issued.finger_q, next_goal_index(progress, limit), zero))
        transition = advance(progress, solved, goal, contacts, self.config.horizon, dropped=dropped, raw_action=actions,
                             command_infeasible=rejected, orientation_relaxation=self.orientation_relaxation,
                             num_states=limit, config=self.config.termination)
        return scores, transition, object_errors(solved, goal), dropped

    @property
    def sim_context(self):
        """Per-world world-model context (gravity, object mass, inertia, friction) for this episode."""
        if self.domain is not None:
            return self.domain.context(self)
        return None

    def engagement_at(self, cursor):
        if self.hand_engagement is None:
            return None
        return self.hand_engagement.at(cursor), self.hand_engagement.share_at(cursor)

    def contact_guidance(self, state, cursor, previous=None, issued_finger=None):
        guidance = self._contact_guidance(state, cursor)
        bonus = None
        if self.abd_penalty is not None and issued_finger is not None:
            # Finger abduction commands the real hand cannot reach (training-only).
            from .perception import abd_violation

            weight, limits = self.abd_penalty
            bonus = -weight * abd_violation(issued_finger, limits)
        if self.contact_transfer is not None:
            spin = self.contact_transfer.spin(state.object_twist, self.ref["object_twist_ref"][cursor])
            bonus = spin if bonus is None else bonus + spin
        if self.rotation_recovery is not None:
            from .mdp import orientation_error

            weight, sigma = self.rotation_recovery
            target = self.ref["object_pose_ref"][cursor][..., 3:]
            error = torch.linalg.vector_norm(orientation_error(state.object_pose[..., 3:], target), dim=-1)
            recovery = weight * torch.exp(-error / sigma)
            bonus = recovery if bonus is None else bonus + recovery
        if self.position_precision is not None:
            weight, sigma = self.position_precision
            target = self.ref["object_pose_ref"][cursor][..., :3]
            error = torch.linalg.vector_norm(state.object_pose[..., :3] - target, dim=-1)
            precision = weight * torch.exp(-error / sigma)
            bonus = precision if bonus is None else bonus + precision
        if self.rotation_precision is not None:
            from .mdp import orientation_error

            weight, sigma = self.rotation_precision
            target = self.ref["object_pose_ref"][cursor][..., 3:]
            error = torch.linalg.vector_norm(orientation_error(state.object_pose[..., 3:], target), dim=-1)
            precision = weight * torch.exp(-error / sigma)
            bonus = precision if bonus is None else bonus + precision
        if self.object_smoothness is not None and previous is not None:
            # Object acceleration tracking: the per-control change of the object twist should match the reference's.
            weight, sigma_angular, sigma_linear = self.object_smoothness
            twist = self.ref["object_twist_ref"]
            reference_change = twist[cursor] - twist[(cursor - 1).clamp_min(0)]
            change = state.object_twist - previous.object_twist - reference_change
            smooth = .5 * weight * (torch.exp(-torch.linalg.vector_norm(change[..., 3:], dim=-1) / sigma_angular)
                                    + torch.exp(-torch.linalg.vector_norm(change[..., :3], dim=-1) / sigma_linear))
            bonus = smooth if bonus is None else bonus + smooth
        if self.inhand_smoothness is not None and previous is not None:
            # In-hand rattle: the per-control change of the object's angular velocity relative to the nearer
            # wrist should match the reference's. Reward only; uses the simulator state.
            weight, sigma = self.inhand_smoothness
            obj, wrist = self.ref["object_twist_ref"], self.ref["wrist_twist_ref"]
            prior = (cursor - 1).clamp_min(0)
            reference_change = ((obj[cursor, None, 3:] - wrist[cursor][..., 3:])
                                - (obj[prior, None, 3:] - wrist[prior][..., 3:]))
            change = ((state.object_twist[:, None, 3:] - state.wrist_twist[..., 3:])
                      - (previous.object_twist[:, None, 3:] - previous.wrist_twist[..., 3:]))
            error = torch.linalg.vector_norm(change - reference_change, dim=-1)
            distance = torch.linalg.vector_norm(state.object_pose[:, None, :3] - state.wrist_pose[..., :3], dim=-1)
            nearer = distance.argmin(-1, keepdim=True)
            inhand = weight * torch.exp(-error.gather(-1, nearer).squeeze(-1) / sigma)
            bonus = inhand if bonus is None else bonus + inhand
        if bonus is None:
            return guidance
        if guidance is None:
            return torch.zeros_like(bonus, dtype=torch.bool), bonus
        return guidance[0], guidance[1] + bonus

    def _contact_guidance(self, state, cursor):
        if self.finger_contact is not None:
            return self.finger_contact(state, cursor)
        if self.contact_schedule is None:
            return None
        from .round3_task import guidance

        return guidance(self.hand_object_geometry, state, cursor, self.contact_schedule)

    def assisted_wrench(self, state, goal, cursor):
        from .round3_assistance import wrench

        body = self.batch.layout.object_body_id
        mass = float(self.model.body_mass[body])
        # An isotropic effective inertia keeps the controller in world coordinates.
        inertia = float(self.model.body_inertia[body].mean())
        phase = self.contact_schedule[0][cursor]
        return wrench(state, goal, phase, self.assistance_scale, mass, inertia)

    def step(self, actions, *, auto_reset=True):
        if self.progress is None:
            raise RuntimeError("Reset the simulator before stepping")
        if actions.shape != (self.num_envs, 52) or actions.device != self.device:
            raise ValueError("Expected one device-local 52D action per environment")
        with self.batch.stream():
            progress, history = self.progress, self.history
            prior_state = self._state
            limit = self.limit(progress.cursor)
            parts = self.fused
            goal, decoded = (self._part_decode if parts is None else parts.decode)(actions, progress, history)
            rejected = decoded.command_infeasible
            if not auto_reset and bool(rejected.any()):
                raise CommandInfeasible("No feasible wrist command at the next reference step")
            # All CUDA worlds solve together. A rejected training world receives a
            # hold target, zero reward and an explicit reset after the other worlds solve.
            hold = history.previous_command
            safe = Command(torch.where(rejected[:, None], hold.finger_q, decoded.issued.finger_q),
                           torch.where(rejected[:, None, None], hold.wrist_pose, decoded.issued.wrist_pose))
            decoded = replace(decoded, issued=safe, issued_wrist_twist=torch.where(
                rejected[:, None, None], 0., decoded.issued_wrist_twist))
            sent = self._executed(decoded.issued, history.previous_command)
            if self.perception is not None:
                sent = (self._part_carry_out if parts is None else parts.carry_out)(self.perception_state, sent, self._state)
            self.sent_command = sent
            # Transitions moved by something the world model cannot see (kicks and pushes): kept out of its training data.
            self.unmodelled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if self.object_kicks is not None:
                self._kick_object()
            if self.slip is not None:
                self._slip_object(progress.cursor)
            if self.object_push is not None:
                if self.assistance_scale is not None:
                    raise ValueError("Training pushes and the assistance wrench share one slot")
                self._push_object()
            if self.assistance_scale is None:
                contacts = self.batch.step(sent)
            else:
                applied = self.assisted_wrench(self._state, goal, next_goal_index(progress, limit))
                self.applied_training_wrench = torch.where(rejected[:, None], 0., applied)
                applied_slot = self.batch.training_object_wrench
                applied_slot.copy_(self.applied_training_wrench)
                try:
                    contacts = self.batch.step(sent)
                finally:
                    applied_slot.zero_()
            solved = self.batch.state()
            sensing = self.perception_state if self.perception is not None else None
            scores, transition, error, dropped = (self._part_judge if parts is None else parts.judge)(
                actions, decoded, goal, progress, history, prior_state, solved, contacts, sensing)
            if self.episode_cap is not None and self.reset_sampler is not None and auto_reset:
                transition = self.episode_cap.apply(transition)
            self.progress = transition.progress
            self.history = commit_history(history, decoded)
            self._state = solved
            if self.perception is not None:
                self.perception_state = (self._part_remember if parts is None else parts.remember)(
                    self.perception_state, solved, transition.progress.steps, decoded.issued)
            final_observation = self._observation()
            # Masked CUDA reset avoids materializing dynamic world IDs in the learner hot path.
            if auto_reset:
                if self.reset_sampler is not None:
                    self.reset_sampler.observe(
                        cursor=transition.progress.cursor, active=progress.cursor < limit - 1,
                        failure=transition.failure, dropped=dropped, feasible=~rejected,
                        valid=~(transition.numerical_failure | contacts.overflow), error=error,
                        reward=scores.total, loaded=contacts.fraction.reshape(self.num_envs, 2, -1).gt(0).any(-1),
                    )
                next_observation = self._reset(transition.done, None)
            else:
                next_observation = final_observation
            if self.domain is not None:
                self.domain.slip(self)
        self.cycles += 1
        return EnvStep(next_observation, final_observation, solved, goal, scores, contacts, decoded, transition, error, dropped)
