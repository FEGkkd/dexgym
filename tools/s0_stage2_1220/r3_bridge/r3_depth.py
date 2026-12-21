"""Read-only native D435 RGB-D to R3 mixed XYZRGB. No pose or mask inputs."""
import numpy as np


def _array(name, value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite numeric {shape}")
    return a.astype(np.float64)


def _rotation(name, value):
    r = _array(name, value, (3, 3))
    if np.max(np.abs(r.T @ r - np.eye(3))) > 1e-5 or np.linalg.det(r) <= 0:
        raise ValueError(f"{name} is not a proper rotation")
    return r


def _pose(name, value):
    t = _array(name, value, (4, 4))
    _rotation(name, t[:3, :3])
    if not np.allclose(t[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError(f"bad homogeneous row in {name}")
    return t


def _camera(stream):
    h, w = stream["height"], stream["width"]
    if any(type(x) is not int or x <= 0 for x in (h, w)):
        raise ValueError("invalid camera dimensions")
    k = _array("k", np.reshape(stream["k"], (3, 3)), (3, 3))
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] or k[1, 0]
            or not np.array_equal(k[2], [0, 0, 1]) or np.any(stream.get("d", []))):
        raise ValueError("expected undistorted pinhole intrinsics")
    return (h, w), k


class InsufficientPoints(ValueError):
    def __init__(self,n):
        self.count=int(n)
        super().__init__(f'insufficient D435 ROI points: {n} < 1024')


class DepthAdapter:
    """Use d435.json and the complete hand-eye calibration.json from real_check.py.

    An unaccepted profile permits inspection only. Check the stream's Kd and Kc
    with check_intrinsics before processing frames. No hardware or I/O here.
    """

    def __init__(self, cfg: dict, profile: dict):
        try:
            self._configure(cfg, profile)
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError(f"invalid D435 configuration or calibration: {exc}") from exc

        # Identical priority and tie breaking to sensor435.D435Render.
        y, x = np.indices(self.depth_shape)
        pattern = np.array([[0]])
        while len(pattern) < 16:
            pattern = np.block([[4*pattern, 4*pattern+2], [4*pattern+3, 4*pattern+1]])
        rank = pattern[y % 16, x % 16] + np.random.default_rng(7).random(y.shape)
        self._order = np.argsort(rank.ravel())
        u = (x.ravel()[self._order] - self.kd[0, 2]) / self.kd[0, 0]
        v = (y.ravel()[self._order] - self.kd[1, 2]) / self.kd[1, 1]
        rays = np.column_stack((u, v, np.ones_like(u)))
        self._rays = np.ascontiguousarray(self._rdc @ rays.T)
        # Conservative ray-depth interval for the entire box. For corrected
        # colour coordinates (X,Y,Z), the uncorrected z is aZ+bX+cY.
        # Discard rays guaranteed outside before the expensive full projection.
        a,b,c=self._abc
        coeff=np.array([b,c,a]) @ np.linalg.inv(self._ref_r)
        center=-coeff@self._ref_t-self._tdc[2]
        extent=np.abs(coeff)@self._roi
        self._interval=None
        if self._rays[2].min()>0:
            self._interval=(np.floor(1000*(center-extent)/self._rays[2])-1,
                            np.ceil(1000*(center+extent)/self._rays[2])+1)

    def _configure(self, cfg, profile):
        if (cfg.get("depthEncoding", "16UC1") != "16UC1"
                or cfg.get("colorEncoding", "rgb8") != "rgb8"
                or cfg.get("xyzrgb_points", 1024) != 1024 or cfg.get("stride", 1) != 1):
            raise ValueError("R3 expects native 16UC1 millimetres, rgb8 and 1024 points")
        self.depth_shape, self.kd = _camera(cfg["depth"])
        self.color_shape, self.kc = _camera(cfg["color"])
        self._lo, self._hi = _array("z_limits_m", cfg["z_limits_m"], (2,))
        self._roi = _array("roi_ref_m", cfg["roi_ref_m"], (3,))
        if not 0 < self._lo < self._hi <= 65.535 or np.any(self._roi <= 0):
            raise ValueError("invalid metric depth limits or ROI")
        self._accepted = profile["accepted"]
        if type(self._accepted) is not bool:
            raise ValueError("accepted must be a boolean")
        self._abc = _array("a_b_c", profile["depth_correction"]["a_b_c"], (3,))
        if self._abc[0] <= 0:
            raise ValueError("invalid depth correction at optical axis")

        # cfg stores the matrix already reshaped from ROS column-major data.
        self._rdc = _rotation("depth_to_color", cfg["ext"]["R"])
        self._tdc = _array("depth_to_color.t", cfg["ext"]["t"], (3,))
        world = _pose("world_from_reference", cfg["world_from_reference"])
        camera = _pose("T_simworld_camera", profile["T_simworld_camera"])
        # A new hand-eye profile may move the camera relative to the simulated
        # placement. Only the R3 reference frame must stay fixed.
        checks = (
            (world, _pose("T_simworld_reference", profile["T_simworld_reference"])),
            (np.linalg.solve(world, camera), _pose("T_reference_camera", profile["T_reference_camera"])),
        )
        if any(np.max(np.abs(a - b)) > 1e-5 for a, b in checks):
            raise ValueError("R3 reference and hand-eye transforms disagree")
        self._ref_r = world[:3, :3].T @ camera[:3, :3]
        self._ref_t = world[:3, :3].T @ (camera[:3, 3] - world[:3, 3])

    def check_intrinsics(self, Kd, Kc):
        for name, actual, expected in (("Kd", Kd, self.kd), ("Kc", Kc, self.kc)):
            k = _array(name, actual, (3, 3))
            if np.asarray(actual).dtype.kind != "f" or np.max(np.abs(k - expected)) > 1e-3:
                raise ValueError(f"{name} must be floating point and match d435.json")

    def convert(self, depth_mm, rgb):
        """Return float32 [1024,6] in W metres and RGB [0,1], plus diagnostics.

        valid_count is the ROI count within scanned_count priority pixels.
        rgb_median_8bit is median BT.601 luma of the 1024 selected RGB triplets.
        """
        if (not isinstance(depth_mm, np.ndarray) or depth_mm.dtype != np.uint16
                or depth_mm.shape != self.depth_shape):
            raise ValueError(f"expected uint16 depth in millimetres {self.depth_shape}")
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.shape != self.color_shape + (3,)):
            raise ValueError(f"expected uint8 RGB {self.color_shape + (3,)}")
        for n in (min(65536, depth_mm.size), depth_mm.size):
            try:
                with np.errstate(invalid="raise", divide="raise", over="raise"):
                    raw=depth_mm.ravel()[self._order[:n]]
                    rays=self._rays[:,:n]
                    if self._interval is not None:
                        lo, hi = self._interval
                        pick=np.flatnonzero((raw>=lo[:n]) & (raw<=hi[:n]))
                        rays=rays[:,pick]
                        raw=raw[pick]
                    xyz, u, v, valid = self._project(raw,rays)
            except FloatingPointError as exc:
                raise ValueError("invalid D435 projection") from exc
            if len(valid) >= 1024:
                break
            if n == depth_mm.size:
                raise InsufficientPoints(len(valid))

        ids = valid[:1024]
        colors = rgb[v[ids].astype(np.intp), u[ids].astype(np.intp)]
        points = np.column_stack((xyz[:, ids].T, colors / 255.)).astype(np.float32)
        if not np.isfinite(points).all():
            raise ValueError("non-finite D435 output")
        return points, dict(valid_count=len(valid), scanned_count=n,
                            calibration_accepted=self._accepted,
                            rgb_median_8bit=float(np.median(colors @ [0.299, 0.587, 0.114])))

    def _project(self, raw,rays):
        # Keep arrays in priority order. Mask missing/behind-camera samples
        # before division, without allocating a gather of the full ray table.
        pc = rays * (raw * .001)
        pc += self._tdc[:, None]
        x, y, z = pc
        inside = (raw != 0) & (z > 0)
        pc[:, ~inside] = np.array([[0.], [0.], [1.]])
        a, b, c = self._abc
        factor = a + (b*x + c*y) / z
        if np.any(factor <= 0):
            raise ValueError("nonpositive depth correction")
        corrected = pc / factor
        ref = self._ref_r @ corrected + self._ref_t[:, None]
        # Match the real D435 cloud and real_check.py (nearest RGB pixel).
        u = np.rint(x*self.kc[0, 0]/z + self.kc[0, 2])
        v = np.rint(y*self.kc[1, 1]/z + self.kc[1, 2])
        h, w = self.color_shape
        inside &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        inside &= (corrected[2] > self._lo) & (corrected[2] < self._hi)
        inside &= (np.abs(ref) < self._roi[:, None]).all(axis=0)
        return ref, u, v, np.flatnonzero(inside)
