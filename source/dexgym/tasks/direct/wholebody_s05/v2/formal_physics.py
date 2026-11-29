"""Sampled simulation checks for candidate training, separate from deployment proof."""

import ctypes
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..v1.task.native_sweep import GAP_REPORT_CAP_M, NativeSweep
from ..v1.task.physics import CpuServo
from ..v1.task.safety import SafetyProjection

MAX_STEP_RAD = [.027] * 14 + [.100] * 40
NOMINAL_GAP_M = 0.
DYNAMIC_GAP_M = -.001


class _Sampler(ctypes.Structure):
    _fields_ = [("model", ctypes.c_void_p), ("workers", ctypes.POINTER(ctypes.c_void_p)),
                ("count", ctypes.c_int)]


def build_command(directory, library):
    mj = Path(mujoco.__file__).resolve().parent
    binary = next(mj.glob("libmujoco.so*"))
    src = Path(__file__).with_name("sampled_geometry.c")
    return ["cc", "-fPIC", "-shared", "-std=c11", "-O3", "-fopenmp", "-I", str(mj / "include"),
            str(src), str(binary), f"-Wl,-rpath,{mj}", "-lm", "-o", str(directory / library)]


class NativeSampledGeometry:
    """Query all signed collision pairs with independent worker-owned mjData."""

    def __init__(self, robot, library, workers):
        if workers < 1:
            raise ValueError("At least one independent native geometry worker is required")
        self.data = [mujoco.MjData(robot.model) for _ in range(workers)]
        addresses = (ctypes.c_void_p * workers)(*(data._address for data in self.data))
        self.sampler = _Sampler(robot.model._address, addresses, workers)
        self.robot = robot
        dll = ctypes.CDLL(str(library))
        self.query = dll.s05_geometry
        int32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        float32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        float64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integer = ctypes.c_int
        self.query.argtypes = (ctypes.POINTER(_Sampler), int32, int32, float64, integer, integer,
                               integer, float32, integer, float32)
        self.query.restype = None
        self.indices = np.ascontiguousarray(robot.q_indices, dtype=np.int32)
        self.pairs = np.ascontiguousarray(np.stack((robot.geom_a, robot.geom_b), -1), dtype=np.int32)
        self.radii = np.ascontiguousarray(robot.radius, dtype=np.float64)

    def __call__(self, q, active, *, static):
        if q.shape != (len(active), len(self.indices)):
            raise ValueError("Geometry query requires the canonical position array")
        ids = active.nonzero().flatten()
        if not ids.numel():
            return q.new_full((len(q),), GAP_REPORT_CAP_M), active
        positions = q[ids].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
        positions, reverse = np.unique(positions, axis=0, return_inverse=True)
        out = np.empty((len(positions), 2), dtype=np.float32)
        self.query(ctypes.byref(self.sampler), self.indices, self.pairs, self.radii, len(self.pairs),
                   len(self.indices), len(positions), positions, static, out)
        values = torch.as_tensor(out[reverse], device=q.device)
        gap, permit = q.new_full((len(q),), GAP_REPORT_CAP_M), torch.zeros_like(active)
        gap[ids] = values[:, 0]
        separation = gap >= NOMINAL_GAP_M if static else gap > DYNAMIC_GAP_M
        permit[ids] = values[:, 1] == 1
        return gap, permit & torch.isfinite(gap) & separation


class SampledProjection(SafetyProjection):
    """Check legal command endpoints and integrated states; grant no swept-path proof."""

    def __init__(self, robot, device, geometry):
        sweep = NativeSweep(robot)
        sweep.clearance = NOMINAL_GAP_M
        super().__init__(robot, device=device, max_step=MAX_STEP_RAD, sweep=sweep)
        self.geometry = geometry

    def permitted_paths(self, start, end, candidate):
        _, valid = self.geometry(end, candidate, static=True)
        return valid

    def sampled_state(self, q, active):
        return self.geometry(q, active, static=False)


class SampledCpuServo(CpuServo):
    """Use the same signed 500 Hz contact rule as the candidate library."""

    def _path_valid(self, guard, before, actual, gap):
        return np.isfinite(gap) and min(gap, float(np.float32(gap))) > DYNAMIC_GAP_M

    def _contact_valid(self, data, depth):
        if not np.isfinite(depth):
            return False
        for contact in data.contact:
            if not np.isfinite(contact.dist):
                return False
            if contact.dist <= DYNAMIC_GAP_M:
                a, b = map(int, contact.geom)
                gap = mujoco.mj_geomDistance(self.model, data, a, b, GAP_REPORT_CAP_M, None)
                if not np.isfinite(gap) or min(gap, float(np.float32(gap))) <= DYNAMIC_GAP_M:
                    return False
        return True
