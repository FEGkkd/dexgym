"""Read-only, last-substep hand wrenches on the Cube1 center of mass."""

import torch

from ..physics.contract import HAND_REGIONS, SIDES, SUBSTEPS
from .qualification import _measured_step


SLIP_SPEED_MPS = .005
SLIP_CLASSES = ("low_tangential_speed", "sliding_speed", "speed_unavailable")
WRENCH_FIELDS = ("force_on_object_world_n", "force_moment_world_nm", "direct_torsional_torque_world_nm",
                 "direct_rolling_torque_world_nm", "total_torque_at_object_com_world_nm")


def resolve_object_wrench(frame, contact_wrench, point, com, object_is_second):
    """Transform force and free couple from MuJoCo's contact frame to world."""
    sign = torch.where(object_is_second, 1., -1.)[:, None]
    axes = frame.transpose(-2, -1)
    # The solver wrench is for geom[1]. Rows of frame are the world axes
    # of the contact coordinates, so contact -> world uses its transpose.
    force = (axes @ contact_wrench[:, :3, None]).squeeze(-1) * sign
    direct_torque = (axes @ contact_wrench[:, 3:, None]).squeeze(-1) * sign
    torsional_torque = frame[:, 0] * (contact_wrench[:, 3, None] * sign)
    arm = point - com
    moment = torch.cross(arm, force, dim=-1)
    return dict(arm_world_m=arm, force_on_object_world_n=force, force_moment_world_nm=moment,
                direct_torsional_torque_world_nm=torsional_torque,
                direct_rolling_torque_world_nm=direct_torque - torsional_torque,
                total_torque_at_object_com_world_nm=moment + direct_torque)


class LastWarpSubstepWrench:
    """Tap the existing Warp contact-force reduction before reset or endpoint kinematics."""

    def __init__(self, physical):
        self.physical = physical
        self.batch = physical.batch
        batch = self.batch
        self.reason = None
        if physical.device.type != "cuda":
            self.reason = "The last-substep collector currently supports only the real Warp training contact buffers."
            self.slip_available = False
            return
        required = ("_contacts", "_force", "_nacon", "_world", "_pairs", "_contact_index")
        missing = [name for name in required if not hasattr(batch, name)]
        missing += [f"data.{name}" for name in ("contact", "xipos", "time", "overflow")
                    if not hasattr(batch.data, name)]
        for name in ("frame", "pos", "dist", "dim", "efc_address"):
            if not hasattr(getattr(batch.data, "contact", None), name):
                missing.append(f"data.contact.{name}")
        if missing:
            self.reason = "Required Warp fields unavailable: " + ", ".join(missing)
            self.slip_available = False
            return
        import warp as wp

        self.local_wrench = wp.to_torch(batch._force)
        if self.local_wrench.ndim != 2 or self.local_wrench.shape[-1] != 6:
            self.reason = "The installed Warp contact-force output has no 6D local force/torque layout."
            self.slip_available = False
            return
        self.slip_available = all(hasattr(batch.data, name) for name in ("cvel", "subtree_com"))
        self.geombodies = torch.as_tensor(batch.model.geom_bodyid, dtype=torch.long, device=physical.device)
        self.bodyroots = torch.as_tensor(batch.model.body_rootid, dtype=torch.long, device=physical.device)

    def describe(self):
        return dict(available=self.reason is None, unavailable_reason=self.reason,
                    slip_speed_available=self.slip_available, sliding_speed_threshold_mps=SLIP_SPEED_MPS,
                    slip_speed_unavailable_reason=(
                        None if self.slip_available else self.reason or "Warp cvel or subtree_com is unavailable."
                    ),
                    slip_classes=SLIP_CLASSES,
                    temporal_support="last real solver substep, sampled inside contact reduction before auto-reset",
                    interval_contact_fraction_and_peak="reported separately over the control interval",
                    force_units="N", torque_units="N*m", position_and_moment_arm_units="m",
                    basis="world XYZ; force on Cube1; torque about its inertial center",
                    torsion="direct normal-axis couple from solver; condim 3 gives no torsional/rolling constraint",
                    slide_definition="tangential relative contact speed, not a solver stick/slip label",
                    convention_sources=[
                        "https://mujoco.readthedocs.io/en/3.9.0/programming/simulation.html",
                        "https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/smooth.py",
                        "https://mujoco.readthedocs.io/en/4.0.1/_modules/mujoco_warp/_src/sensor.html",
                    ])

    def measure(self, action):
        if self.reason is not None:
            step, elapsed = _measured_step(self.physical, action)
            return step, elapsed, None
        reduce_contacts = self.batch._contacts
        count = 0
        last = None

        def observe():
            nonlocal count, last
            result = reduce_contacts()
            count += 1
            if count == SUBSTEPS:
                last = self._read()
            return result

        self.batch._contacts = observe
        try:
            step, elapsed = _measured_step(self.physical, action)
        finally:
            self.batch._contacts = reduce_contacts
        if last is None:
            self.reason = f"Observed {count} contact reductions, expected {SUBSTEPS} for a last-substep sample."
        return step, elapsed, last

    def _read(self, worlds=None):
        import warp as wp

        batch = self.batch
        contact = batch.data.contact
        world = batch._world.long()
        pair = batch._pairs.long()
        valid = (batch._contact_index < batch._nacon.reshape(-1)[0]) & (world >= 0) & (world < batch.num_envs)
        if worlds is not None:
            valid &= torch.isin(world, worlds)
        valid &= ((pair >= 0) & (pair < batch.model.ngeom)).all(-1)
        a, b = pair.clamp(0, batch.model.ngeom - 1).T
        sides_a, sides_b = batch._hand_side[a], batch._hand_side[b]
        object_a, object_b = batch._object_geoms[a], batch._object_geoms[b]
        valid &= (object_a & (sides_b >= 0)) | (object_b & (sides_a >= 0))
        rows = valid.nonzero().flatten()
        world, pair = world[rows], pair[rows]
        second_is_object = object_b[rows]
        side = torch.where(second_is_object, sides_a[rows], sides_b[rows])
        hand_geom = torch.where(second_is_object, pair[:, 0], pair[:, 1])
        region = batch._hand_region[hand_geom]
        point = wp.to_torch(contact.pos)[rows]
        frame = wp.to_torch(contact.frame).reshape(-1, 3, 3)[rows]
        local = self.local_wrench[rows]
        address = wp.to_torch(contact.efc_address).reshape(len(batch._world), -1)[rows, 0]
        dimension = wp.to_torch(contact.dim)[rows]
        com = wp.to_torch(batch.data.xipos)[:, batch.layout.object_body_id].clone()
        world_overflow = batch._overflow.reshape(batch.num_envs, -1).ne(0).any(-1)
        finite = torch.isfinite(torch.cat((point, frame.flatten(1), local, com[world]), -1)).all(-1)
        solver_row_valid = finite & ~world_overflow[world] & (address >= 0)
        loaded = solver_row_valid & local.ne(0).any(-1)
        tangential = point.new_full((len(rows),), float("nan"))
        relative = torch.full_like(point, float("nan"))
        if self.slip_available:
            body = self.geombodies[pair]
            root = self.bodyroots[body]
            com_root = wp.to_torch(batch.data.subtree_com)[world[:, None], root]
            velocity = wp.to_torch(batch.data.cvel)[world[:, None], body]
            point_velocity = velocity[..., 3:] + torch.cross(velocity[..., :3], point[:, None] - com_root, dim=-1)
            relative = point_velocity[:, 1] - point_velocity[:, 0]
            local_velocity = (frame @ relative[..., None]).squeeze(-1)
            tangential = local_velocity[:, 1:].norm(dim=-1)
        resolved = resolve_object_wrench(frame, local, point, com[world], second_is_object)
        return dict(
            world=dict(object_com_world_m=com, solver_clock_s=wp.to_torch(batch.data.time).reshape(-1).clone(),
                       overflow=world_overflow),
            contacts=dict(world=world, geometry_pair=pair, hand_side=side, hand_region=region,
                          object_is_second_geometry=second_is_object, point_world_m=point, frame_world_rows=frame,
                          distance_m=wp.to_torch(contact.dist)[rows], solver_contact_dimension=dimension,
                          constraint_address=address, solver_row_valid=solver_row_valid, loaded=loaded,
                          geom_index_1_local_wrench_force_then_torque=local,
                          relative_velocity_geom1_minus_geom0_world_mps=relative,
                          tangential_relative_speed_mps=tangential, **resolved),
        )


def select_wrench_candidates(sample, worlds):
    contacts = sample["contacts"]
    included = torch.isin(contacts["world"], worlds)
    fields = {field: value[included] for field, value in contacts.items()}
    lookup = torch.empty_like(sample["world"]["overflow"], dtype=torch.long)
    lookup[worlds] = torch.arange(len(worlds), device=worlds.device)
    fields["candidate_row"] = lookup[fields["world"]]
    active = fields["loaded"]
    group = 2 * fields["candidate_row"][active] + fields["hand_side"][active]
    totals = {name: fields[name].new_zeros((2 * len(worlds), 3)).index_add_(0, group, fields[name][active])
              .reshape(len(worlds), 2, 3) for name in WRENCH_FIELDS}
    totals["loaded_contact_count"] = torch.bincount(group, minlength=2 * len(worlds)).reshape(-1, 2)
    return dict(world_indices=worlds, sample={field: value[worlds] for field, value in sample["world"].items()},
                contacts=fields, net_on_object_by_hand=totals)


def summarize_wrench_groups(samples):
    count_key = "loaded_last_substep_contact_rows"
    table = []
    for side, handedness in enumerate(SIDES):
        for region, digit in enumerate(HAND_REGIONS):
            for code, kind in enumerate(SLIP_CLASSES):
                row = dict(hand=handedness, region=digit, slip_class=kind)
                selected = []
                for fields in samples:
                    speed = fields["tangential_relative_speed_mps"]
                    finite = torch.isfinite(speed)
                    classes = (finite & (speed < SLIP_SPEED_MPS), finite & (speed >= SLIP_SPEED_MPS), ~finite)
                    use = fields["loaded"] & (fields["hand_side"] == side) & (fields["hand_region"] == region)
                    selected.append((fields, use & classes[code]))
                row[count_key] = count = sum(int(use.sum()) for _, use in selected)
                for key in WRENCH_FIELDS:
                    # Mean per loaded contact row, not impulse or a force
                    # that acted over the whole 20 ms interval.
                    total = sum((fields[key][use].sum(0) for fields, use in selected), start=0)
                    row[f"mean_{key}"] = (total / count).tolist() if count else None
                table.append(row)
    return table
