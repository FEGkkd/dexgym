"""Native MuJoCo CPU worlds from the shared compiled scene."""

import mujoco
import numpy as np

from .contract import Physics


class NativePhysics(Physics):
    def __init__(self, model=None, num_envs=1, *, object_asset=None):
        super().__init__(model, num_envs, object_asset=object_asset)
        self.data = tuple(mujoco.MjData(self.model) for _ in range(num_envs))
        self.reset()

    def _reset_backend(self, ids, qpos, qvel, command):
        for row, env in enumerate(ids):
            data = self.data[env]
            mujoco.mj_resetData(self.model, data)
            data.qpos[:] = qpos[row]
            data.qvel[:] = qvel[row]
            data.ctrl[self.layout.actuator_ids] = command[row]
            mujoco.mj_forward(self.model, data)
            self._assert_no_warnings(env, data)

    def _apply_finger_backend(self, command):
        for row, data in zip(command, self.data, strict=True):
            data.ctrl[self.layout.actuator_ids] = row

    def _assert_no_warnings(self, env, data):
        warnings = np.flatnonzero(data.warning.number)
        if len(warnings):
            raise RuntimeError(f"MuJoCo solver warning(s) in CPU world {env}: {warnings.tolist()}")

    def _step_backend(self, wrist_qpos, wrist_qvel):
        # Prescribe only the physical wrist DOFs. Their velocities enter the
        # contact Jacobians; the integrated wrist endpoints remain observable.
        layout = self.layout
        for env, data in enumerate(self.data):
            data.qpos[layout.wrist_qpos] = wrist_qpos[env]
            data.qvel[layout.wrist_qvel] = wrist_qvel[env]
            mujoco.mj_step(self.model, data)
            self._assert_no_warnings(env, data)

    def _forward_backend(self):
        for env, data in enumerate(self.data):
            mujoco.mj_forward(self.model, data)
            self._assert_no_warnings(env, data)

    def _kinematics_backend(self):
        for data in self.data:
            mujoco.mj_kinematics(self.model, data)

    def _state_backend(self):
        return (
            np.stack([data.qpos for data in self.data]),
            np.stack([data.qvel for data in self.data]),
            np.stack([data.site_xpos for data in self.data]),
            np.stack([data.qfrc_actuator for data in self.data]),
            np.asarray([data.time for data in self.data]),
        )

    def _read_contacts_backend(self):
        rows = []
        force = np.empty(6)
        for data in self.data:
            contacts = []
            for i in range(data.ncon):
                point = data.contact[i]
                mujoco.mj_contactForce(self.model, data, i, force)
                if np.all(point.geom >= 0):
                    contacts.append(self.layout.contact(point.geom, point.pos, point.frame, point.dist,
                                                        point.friction, force))
            rows.append(tuple(contacts))
        return tuple(rows)
