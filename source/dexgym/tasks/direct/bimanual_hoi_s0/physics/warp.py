"""CUDA MuJoCo Warp worlds compiled from the same native asset."""

from contextlib import contextmanager

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .contract import Physics


class WarpPhysics(Physics):
    def __init__(self, model=None, num_envs=1, *, device="cuda:0", object_asset=None):
        if not str(device).startswith("cuda:") or not torch.cuda.is_available():
            raise RuntimeError("The Warp backend requires a CUDA device")
        super().__init__(model, num_envs, object_asset=object_asset)
        model = self.model
        self.device = device
        wp.init()
        self.stream = wp.Stream(device)
        self.torch_stream = wp.stream_to_torch(self.stream)
        with self.simulation_stream():
            self.sim = mjw.put_model(model)
            # The compound object can generate many more broad-phase pairs than Cube1.
            compound = len(self.layout.object_geom_ids) > 1
            self.data = mjw.make_data(model, nworld=num_envs, nconmax=512 if compound else 128,
                                      njmax=1024 if compound else 512)
            d = self.data
            self._qpos = wp.to_torch(d.qpos)
            self._qvel = wp.to_torch(d.qvel)
            self._ctrl = wp.to_torch(d.ctrl)
            self._wrist_qpos = torch.as_tensor(self.layout.wrist_qpos, device=self.device)
            self._wrist_qvel = torch.as_tensor(self.layout.wrist_qvel, device=self.device)
            self._actuators = torch.as_tensor(self.layout.actuator_ids, device=self.device)
            self._force_api = getattr(mjw, "contact_force", None)
            if self._force_api is not None:
                capacity = d.contact.dist.shape[0]
                self._contact_ids = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32)
                self._contact_forces = wp.zeros(capacity, dtype=wp.spatial_vector)
        self.reset()

    @contextmanager
    def simulation_stream(self):
        caller = torch.cuda.current_stream(self.device)
        self.torch_stream.wait_stream(caller)
        with wp.ScopedDevice(self.device), wp.ScopedStream(self.stream), torch.cuda.stream(self.torch_stream):
            yield
        caller.wait_stream(self.torch_stream)

    def _tensor(self, array, dtype):
        return torch.as_tensor(array, dtype=dtype, device=self.device)

    def _reset_backend(self, ids, qpos, qvel, command):
        with self.simulation_stream():
            selected = self._tensor(ids, torch.long)
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[selected] = True
            mjw.reset_data(self.sim, self.data, reset=wp.from_torch(mask, dtype=wp.bool))
            self._qpos[selected] = self._tensor(qpos, self._qpos.dtype)
            self._qvel[selected] = self._tensor(qvel, self._qvel.dtype)
            self._ctrl[selected[:, None], self._actuators] = self._tensor(command, self._ctrl.dtype)
        self._forward_backend()

    def _apply_finger_backend(self, command):
        with self.simulation_stream():
            self._ctrl[:, self._actuators] = self._tensor(command, self._ctrl.dtype)

    def _step_backend(self, wrist_qpos, wrist_qvel):
        with self.simulation_stream():
            self._qpos[:, self._wrist_qpos] = self._tensor(wrist_qpos, self._qpos.dtype)
            self._qvel[:, self._wrist_qvel] = self._tensor(wrist_qvel, self._qvel.dtype)
            mjw.step(self.sim, self.data)

    def _forward_backend(self):
        with self.simulation_stream():
            mjw.forward(self.sim, self.data)

    def _kinematics_backend(self):
        with self.simulation_stream():
            mjw.kinematics(self.sim, self.data)

    def _state_backend(self):
        d = self.data
        with self.simulation_stream():
            return tuple(array.numpy() for array in (d.qpos, d.qvel, d.site_xpos, d.qfrc_actuator, d.time))

    def _read_contacts_backend(self):
        with self.simulation_stream():
            d = self.data
            overflow = d.overflow.numpy()
            if np.any(overflow):
                raise RuntimeError(f"MuJoCo Warp contact or constraint buffer overflow: {overflow.tolist()}")
            count = int(d.nacon.numpy()[0])
            if count == 0:
                return tuple(() for _ in range(self.num_envs))
            contact = d.contact
            worlds = contact.worldid[:count].numpy()
            geoms = contact.geom[:count].numpy()
            positions = contact.pos[:count].numpy()
            frames = contact.frame[:count].numpy()
            distances = contact.dist[:count].numpy()
            friction = contact.friction[:count].numpy()
            force = None
            if self._force_api is not None:
                self._force_api(self.sim, d, self._contact_ids[:count], False, self._contact_forces[:count])
                force = self._contact_forces[:count].numpy()
        rows = [[] for _ in range(self.num_envs)]
        if not (np.isfinite(positions).all() and np.isfinite(frames).all() and np.isfinite(distances).all()
                and np.isfinite(friction).all() and (force is None or np.isfinite(force).all())):
            raise RuntimeError("MuJoCo Warp produced nonfinite contact data")
        for i, env in enumerate(worlds):
            if 0 <= env < self.num_envs and np.all(geoms[i] >= 0):
                rows[env].append(self.layout.contact(geoms[i], positions[i], frames[i], distances[i],
                                                     friction[i], None if force is None else force[i]))
        return tuple(tuple(row) for row in rows)
