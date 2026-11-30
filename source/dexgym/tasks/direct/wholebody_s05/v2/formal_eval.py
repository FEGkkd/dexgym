"""Matched, actual-physics Validation evaluation for the compact S0-5 Actor."""

from datetime import datetime, timezone

import torch

from ..v1.task.geometry import error6
from ..v1.task.physics import ServoProfile
from ..v1.task.safety import Stop
from ..v1.task.warp import WarpServo
from .formal_catalog import load_catalog
from .formal_physics import NativeSampledGeometry, SampledProjection
from .formal_task import FormalResidualTask


class Evaluation:
    def __init__(self, robot, catalog_dir, library, workers, *, max_penetration_mm=None):
        self.robot = robot
        self.device = torch.device("cuda:0")
        self.catalog, self.manifest = load_catalog(catalog_dir, self.device, split="Validation")
        profile = ServoProfile()
        geometry = NativeSampledGeometry(robot, library, workers)
        self.guard = SampledProjection(robot, self.device, geometry, max_penetration_mm=max_penetration_mm)
        self.max_penetration_mm = max_penetration_mm
        all_starts = self.catalog.fit_pool
        starts = []
        support = {}
        for i, root in enumerate(self.catalog.root_ids):
            matched = all_starts[self.catalog.source[all_starts] == i]
            if not matched.numel():
                support[root] = 0
                continue
            # Start selection is set from reference identities and features only.
            within = torch.linspace(0, len(matched) - 1, min(8, len(matched)), device=self.device).long()
            selected = matched[within]
            starts.append(selected)
            support[root] = len(selected)
        if not starts:
            raise ValueError("Validation has no qualified causal initial states")
        self.starts = torch.cat(starts)
        self.support = support
        self.lengths = self.catalog.remaining[self.starts].clamp_max(160)
        self.physics = WarpServo(robot, len(self.starts), profile)

    @torch.no_grad()
    def run(self, actor, iteration, policy):
        mode = {"B0": "B0", "B54": "B54", "B14-mask": "B14", "B40-mask": "B40"}[policy]
        catalog = self.catalog
        q = catalog.frames.nominal[self.starts]
        task = FormalResidualTask(self.robot, self.physics, self.guard, calibration=self.manifest["calibration"], mode=mode)
        task.reset(torch.arange(len(q), device=self.device), q, torch.zeros_like(q))
        support = 0
        measured = 0
        geometry_scored = 0
        actual_trials = 0
        actual_substeps = 0
        hard = 0
        gap_failures = 0
        rejected = 0
        mask_rows, physical_rows, tip_rows, wrist_rows, angle_rows, pinch_rows = [], [], [], [], [], []
        projection, saturation, safety, torque = [], [], [], []
        measured_depth = []
        arm_margin, limit_risk, joint_velocity = [], [], []
        for tick in range(int(self.lengths.max())):
            planned = tick < self.lengths
            attempted = planned & ~task.needs_reset
            cursor = self.starts + torch.minimum(self.lengths - 1, self.lengths.new_tensor(tick))
            goal = catalog.target(cursor)
            goal = goal._replace(permitted=goal.permitted & planned)
            obs = task.observe(goal)
            action = torch.zeros_like(q) if policy == "B0" else actor(obs)
            row = task.step(action, truncated=self.lengths == tick + 1)
            active = row.valid & planned
            physical = planned & (row.substeps > 0)
            geometry = task.geometry(torch.nan_to_num(row.x1_pre_reset[:, :54]))
            desired = goal.geometry
            masks = desired.geometry_mask
            wrist = (geometry.wrist - desired.wrist).norm(dim=-1).amax(-1) * 1000
            rot = error6(geometry.wrist, geometry.rotation, desired.wrist, desired.rotation)[..., 3:]
            wrist_angle = rot.norm(dim=-1).amax(-1).rad2deg()
            tips = (geometry.tips - desired.tips).norm(dim=-1) * 1000
            pinch = (geometry.pinch - desired.pinch).norm(dim=-1) * 1000
            # Failed frames stay in the planned denominator. Matched
            # observations and failure-aware distributions are both reported.
            mask_rows.append(planned)
            score = active & masks.tips.flatten(1).all(-1)
            physical_rows.append(score)
            tip_rows.append(torch.where(active[:, None, None] & masks.tips, tips, torch.nan))
            wrist_rows.append(torch.where(active & masks.wrist_position.all(-1), wrist, torch.nan))
            angle_rows.append(torch.where(active & masks.wrist_orientation.all(-1), wrist_angle, torch.nan))
            pinch_rows.append(torch.where(active[:, None, None] & goal.pinch_active & masks.pinch, pinch, torch.nan))
            arm_margin.append(row.costs["arm_margin"][active])
            limit_risk.append(row.costs["directional_limit_risk"][active])
            joint_velocity.append(row.x1_pre_reset[physical, 54:].abs().amax(-1))
            torque.append(row.torque[physical].abs().amax((1, 2)))
            safety.append(row.minimum_gap_m[physical])
            measured_depth.append(row.contact_depth_m[physical])
            projection.append(((row.requested - row.c).abs().amax(-1) > 1e-6)[planned])
            saturation.append((row.action.abs().amax(-1) >= .98)[planned])
            support += int(planned.sum())
            measured += int(active.sum())
            geometry_scored += int(score.sum())
            actual_trials += int(physical.sum())
            actual_substeps += int(row.substeps[planned].sum())
            hard += int((row.safety_failure & attempted).sum())
            rejected += int((attempted & (row.events & Stop.PATH_REJECTED).ne(0)).sum())
            gap = row.minimum_gap_m
            below_limit = gap <= -.001 if self.guard.max_depth_m is None else gap < -self.guard.max_depth_m
            gap_failures += int((physical & (~torch.isfinite(gap) | below_limit
                                             | ~self.guard.measured_depth_valid(row.contact_depth_m))).sum())

        def summary(values):
            data = values.flatten()
            data = data[torch.isfinite(data)]
            if not len(data):
                return dict(n=0, p50=None, p95=None, p99=None, maximum=None)
            q50, q95, q99 = torch.quantile(data, data.new_tensor([.50, .95, .99])).tolist()
            return dict(n=len(data), p50=q50, p95=q95, p99=q99, maximum=float(data.max()))

        tips = torch.stack(tip_rows)
        valid = torch.stack(physical_rows)
        planned = torch.stack(mask_rows)
        tip_max = tips.flatten(2).amax(-1)
        nontarget = torch.tensor(1000., device=self.device)
        composite = torch.where(valid, tip_max, nontarget)[planned]
        wrist = summary(torch.stack(wrist_rows))
        world = summary(tip_max)
        return {
            "evidence_kind": "ACTUAL_MUJOCO", "recorded_at": datetime.now(timezone.utc).isoformat(),
            "learner_iteration": iteration, "policy": policy, "source_role": "VALIDATION_EVALUATION_ONLY",
            "max_penetration_mm": self.max_penetration_mm,
            "selected_root_windows": self.support, "planned_frames": support, "scored_frames": geometry_scored,
            "physics_executed_frames": actual_trials, "actual_substeps": actual_substeps, "hard_failure_intervals": hard,
            "clearance_failure_intervals": gap_failures,
            "rejected_candidate_intervals": rejected,
            "metrics": {"wrist_p95_mm": wrist["p95"], "dynamic_p95_mm": world["p95"],
                        "physical_completion_pct": 100 * measured / support, "saturation_pct": 100 * float(torch.cat(saturation).float().mean()),
                        "projection_pct": 100 * float(torch.cat(projection).float().mean())},
            "wrist_mm": wrist, "wrist_angle_deg": summary(torch.stack(angle_rows)),
            "world_fingertips_mm": {"avg": summary(tips.flatten(2).mean(-1)), "max": world,
                                     "worst_failed_composite": summary(composite),
                                     "failure_cost_mm": float(nontarget),
                                     "per_finger": [[summary(tips[:, :, hand, finger]) for finger in range(5)] for hand in range(2)],
                                     "hit_percent": {str(mm): 100 * int((tip_max[planned] <= mm).sum()) / support for mm in (3,5,10,15)}},
            "pinch_mm": summary(torch.stack(pinch_rows)), "clearance_m": summary(torch.cat(safety)),
            "measured_signed_penetration_mm": summary((-torch.cat(safety) * 1000.).clamp_min(0.)),
            "measured_warp_contact_penetration_mm": summary(torch.cat(measured_depth) * 1000.),
            "max_physical_axis_velocity_rad_s": summary(torch.cat(joint_velocity)),
            "max_physical_axis_force_nm": summary(torch.cat(torque)),
            "motion_continuability": {"arm_margin_penalty": summary(torch.cat(arm_margin)),
                                      "directional_limit_risk": summary(torch.cat(limit_risk))},
        }
