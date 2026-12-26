"""Signed hand-object overlap from the scene's compiled convex narrow phase.

Only geometry is queried. Local witness points supply the rigid-motion derivative
on a fixed contact feature. Changes of feature or deepest pair are nonsmooth.
"""

import os
from copy import deepcopy
from threading import local

import mujoco
import numpy as np
import torch
from torch import nn

from ..mdp import exp_so3, orientation_error, quaternion_product
from ..physics.contract import Layout
from ..physics.wrist_control import SUBSTEPS
from .codec import quat_to_matrix

DEPTH_POSES = int(os.environ.get("DEXGYM_DEPTH_POSES", SUBSTEPS))


def _pose_lerp(a, b, times):
    xyz = torch.lerp(a[..., :3], b[..., :3], times)
    turn = exp_so3(times * orientation_error(a[..., 3:], b[..., 3:]))
    return torch.cat((xyz, quaternion_product(turn, a[..., 3:])), dim=-1)


def depth_query_model(model):
    """The scene reduced to the hand-object depth query: hand-object pairs only, one deepest contact per pair."""
    query = deepcopy(model)
    query.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    layout = Layout(model)
    collides = (model.geom_contype | model.geom_conaffinity) != 0
    hand, part = np.asarray(layout.hand_side) >= 0, np.zeros(model.ngeom, dtype=bool)
    part[list(layout.object_geom_ids)] = True
    query.geom_contype[:] = hand & collides
    query.geom_conaffinity[:] = part & collides
    return query


class CompoundDepth(nn.Module):
    """Private collision scratch, shared with neither the solver nor the WM weights."""

    def __init__(self, model, geometry, *, warp_batch_size=None, contacts_per_world=512):
        super().__init__()
        if warp_batch_size is not None and warp_batch_size < 1:
            raise ValueError("warp_batch_size must be positive")
        self.warp_batch_size = warp_batch_size
        self.model = model
        self.contacts_per_world = contacts_per_world
        self.geometry = geometry
        layout = Layout(model)
        bodies = np.column_stack((layout.wrist_ids, model.jnt_bodyid[layout.joint_ids].reshape(2, 20)))
        by_body = {int(body): i for i, body in enumerate(bodies.flat)}
        carrier = np.full(model.ngeom, -1, dtype=np.int64)
        for geom in np.flatnonzero(layout.hand_side >= 0):
            body = int(model.geom_bodyid[geom])
            while body and body not in by_body:
                body = int(model.body_parentid[body])
            if body in by_body:
                carrier[geom] = by_body[body]
        obj = np.zeros(model.ngeom, dtype=bool)
        obj[list(layout.object_geom_ids)] = True
        # -2 identifies an object part, -1 an unrelated geom, and 0..41 a hand carrier.
        owner = np.where(obj, -2, carrier).astype(np.int32)
        self.register_buffer("query_owner", torch.from_numpy(owner), persistent=False)
        self.cpu_carrier, self.cpu_object = carrier, obj
        self.local = local()
        self.gpu_scratch = {}
        for key, val in (
            ("carrier", carrier),
            ("object_mask", obj),
            ("finger_slots", layout.finger_qpos),
            ("wrist_slots", layout.wrist_qpos.reshape(-1)),
            ("object_slots", layout.object_qpos),
            ("initial_qpos", model.qpos0.copy()),
            ("wxyz", [0, 1, 2, 6, 3, 4, 5]),
        ):
            self.register_buffer(key, torch.as_tensor(val), persistent=False)

    def _native(self, qpos):
        if not hasattr(self.local, "data"):
            self.local.data = mujoco.MjData(self.model)
        data = self.local.data
        records = np.zeros((len(qpos), 2, 8))
        for row, positions in enumerate(qpos.numpy()):
            data.qpos[:] = positions
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_collision(self.model, data)
            c = data.contact
            if not len(c):
                continue
            a, b = c.geom.T
            for hand, other, sign in ((a, b, 1), (b, a, -1)):
                cid = self.cpu_carrier[hand]
                for side in (0, 1):
                    found = self.cpu_object[other] & (cid >= 21 * side) & (cid < 21 * (side + 1))
                    ids = np.flatnonzero(found & (c.dist < -records[row, side, 0]))
                    if len(ids):
                        j = ids[np.argmin(c.dist[ids])]
                        records[row, side] = np.r_[-c.dist[j], cid[j], c.pos[j], sign * c.frame[j, :3]]
        return torch.as_tensor(records, dtype=qpos.dtype)

    def _warp(self, qpos):
        import mujoco_warp as mjw
        import warp as wp
        from ..capture_memory import enable_capture
        from .query_witness import first_witness, max_depth

        device = qpos.device
        n = len(qpos)
        key = (device, n)
        wp.init()
        enable_capture(device)
        caller = torch.cuda.current_stream(device)
        stream = wp.stream_from_torch(caller)
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            if key not in self.gpu_scratch:
                sim = mjw.put_model(self.model)
                d = mjw.make_data(self.model, nworld=n, nconmax=self.contacts_per_world, njmax=1)
                c = d.contact
                views = tuple(
                    wp.to_torch(a) for a in (d.qpos, d.nacon, d.ncollision, c.dist, c.geom, c.worldid, c.pos, c.frame)
                )
                setup = torch.cuda.Stream(device=device)
                setup.wait_stream(caller)
                warp_setup = wp.stream_from_torch(setup)
                with wp.ScopedStream(warp_setup, sync_enter=False, sync_exit=False):
                    mjw.kinematics(sim, d)
                    mjw.collision(sim, d)
                    with wp.ScopedCapture(stream=warp_setup) as capture:
                        mjw.kinematics(sim, d)
                        mjw.collision(sim, d)
                caller.wait_stream(setup)
                self.gpu_scratch[key] = sim, d, views, capture.graph
            _, d, views, graph = self.gpu_scratch[key]
            qbuf, nacon, npairs, dist, geom, worldid, point, frame = views
            qbuf.copy_(qpos)
            if torch.cuda.is_current_stream_capturing():
                with wp.ScopedCapture(stream=stream, external=True):
                    mjw.kinematics(self.gpu_scratch[key][0], d)
                    mjw.collision(self.gpu_scratch[key][0], d)
            else:
                wp.capture_launch(graph, stream=stream)
            cap = len(dist)
            count = nacon[0]
            torch._assert_async((count <= cap) & (npairs[0] <= d.naconmax), "Collision probe buffer exceeded")
            contact = d.contact
            peaks = qpos.new_zeros(2 * n)
            winners = torch.full((2 * n,), cap, device=device, dtype=torch.int32)
            inputs = [d.nacon, contact.worldid, contact.geom, contact.dist, wp.from_torch(self.query_owner)]
            wp.launch(max_depth, dim=cap, inputs=inputs, outputs=[wp.from_torch(peaks)], stream=stream)
            wp.launch(first_witness, dim=cap, inputs=inputs + [wp.from_torch(peaks)],
                      outputs=[wp.from_torch(winners)], stream=stream)
            ids = winners.long().clamp_max(cap - 1)
            a, b = geom[ids].long().clamp(0, self.model.ngeom - 1).unbind(-1)
            hand_a = self.object_mask[b]
            hand = torch.where(hand_a, self.carrier[a], self.carrier[b])
            sign = torch.where(hand_a, 1.0, -1.0)
            raw = torch.cat((peaks[:, None], hand[:, None], point[ids], frame[ids, 0, :] * sign[:, None]), dim=-1)
            return torch.where((winners < cap)[:, None], raw, 0.0).reshape(n, 2, 8)

    @torch.no_grad()
    def query(self, q, wrist, obj):
        """Deepest hand-object contact of each hand: depth, hand carrier, midpoint, normal (n, 2, 8)."""
        positions = self.initial_qpos.to(q).expand(len(q), -1).clone()
        positions[:, self.finger_slots] = q
        positions[:, self.wrist_slots] = wrist.index_select(-1, self.wxyz).flatten(1)
        positions[:, self.object_slots] = obj.index_select(-1, self.wxyz)
        if not q.is_cuda:
            return self._native(positions)
        batch_size = self.warp_batch_size or int(os.environ.get("DEXGYM_DEPTH_BATCH", 0)) or None
        if batch_size is None:
            # The larger query pool has been qualified on a 32 GB RTX 5090.
            memory = torch.cuda.get_device_properties(q.device).total_memory
            batch_size = 2048 if memory >= 30 * 2**30 else 128
        return torch.cat([self._warp(chunk) for chunk in positions.split(batch_size)])

    def _attach(self, records, q, wrist, obj):
        """Give the queried depths their derivative by rigid motion; `obj` is (n, 2, 7), one object pose per hand."""
        depth, carrier, mid, normal = records.split((1, 1, 3, 3), dim=-1)
        if not torch.is_grad_enabled() or not any(x.requires_grad for x in (q, wrist, obj)):
            return depth.squeeze(-1)
        pos, rot = self.geometry.body_frames(q, wrist)
        row = torch.arange(len(q), device=q.device)[:, None]
        hand = carrier.squeeze(-1).long()
        hp = pos.flatten(1, 2)[row, hand]
        hr = rot.flatten(1, 2)[row, hand]
        op = obj[..., :3]
        ort = quat_to_matrix(obj[..., 3:])
        # With normal hand -> object, hand and object witnesses straddle the midpoint.
        with torch.no_grad():
            local_h = hr.mT @ (mid + 0.5 * depth * normal - hp).unsqueeze(-1)
            local_o = ort.mT @ (mid - 0.5 * depth * normal - op).unsqueeze(-1)
        separation = hp - op + (hr @ local_h - ort @ local_o).squeeze(-1)
        return (separation * normal).sum(-1).clamp_min(0.0)

    def forward(self, q, wrist, obj):
        shape = q.shape[:-1]
        q, wrist, obj = q.reshape(-1, 40), wrist.reshape(-1, 2, 7), obj.reshape(-1, 7)
        return self._attach(self.query(q, wrist, obj), q, wrist, obj[:, None].expand(-1, 2, -1)).reshape(*shape, 2)

    @torch.no_grad()
    def interval_poses(self, previous, current, previous_command, issued):
        """The poses `interval` asks the collision query about, one after another for every row: the arguments of `query`."""
        t = torch.arange(DEPTH_POSES, device=current.finger_q.device,
                         dtype=current.finger_q.dtype)[None, :, None] / DEPTH_POSES
        q = torch.lerp(previous.finger_q[:, None], current.finger_q[:, None], t)
        obj = _pose_lerp(previous.object_pose[:, None], current.object_pose[:, None], t)
        wrist = _pose_lerp(previous_command[:, None], issued[:, None], t.unsqueeze(-1))
        return q.reshape(-1, 40), wrist.reshape(-1, 2, 7), obj.reshape(-1, 7)

    def interval(self, previous, current, previous_command, issued, records=None):
        """Estimate the pre-solve configurations of the real interval: all ten, or DEXGYM_DEPTH_POSES evenly spaced ones.

        On the bottle, five instead of ten change the depth by .012 mm on average (p99 .18 mm).

        Fingers and object are interpolated between 50 Hz WM predictions. Wrist
        poses at each solve use the controller's prescribed command trajectory.
        `records`: the answer of `query` to `interval_poses`, if the caller has it already (the query cannot be compiled).
        """
        if records is None:
            records = self.query(*self.interval_poses(previous, current, previous_command, issued))
        with torch.no_grad():
            records = records.reshape(len(current.finger_q), -1, 2, 8)
            # Only the deepest pose of each hand carries a derivative, so only that one needs forward kinematics.
            deepest = records[..., 0].argmax(1)
            records = records.gather(1, deepest[:, None, :, None].expand(-1, -1, -1, 8)).squeeze(1)
            t = deepest.to(current.finger_q.dtype) / DEPTH_POSES
        q = torch.lerp(previous.finger_q, current.finger_q, t.repeat_interleave(20, dim=1, output_size=40))
        obj = _pose_lerp(previous.object_pose[:, None], current.object_pose[:, None], t[..., None])
        wrist = _pose_lerp(previous_command, issued, t[..., None])
        return self._attach(records, q, wrist, obj)
