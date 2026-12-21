"""Optional CPU scan for the read-only D435 adapter. Build beside this file:

g++ -O3 -std=c++17 -fPIC -shared -ffp-contract=off r3_depth_fast.cpp -o _r3_depth_fast.so

No runtime compilation. Missing library uses the reference unless require_native=True.
"""
import ctypes
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .r3_depth import DepthAdapter, InsufficientPoints
else:
    from r3_depth import DepthAdapter, InsufficientPoints


def _load_scan():
    name = "_r3_depth_fast.dll" if sys.platform == "win32" else "_r3_depth_fast.so"
    lib = ctypes.CDLL(str(Path(__file__).resolve().with_name(name)))
    scan = lib.r3_scan_v2
    ranges = lib.r3_ranges_v1
    u16, i32, f64 = (np.ctypeslib.ndpointer(dtype=dt, flags="C_CONTIGUOUS, ALIGNED")
                     for dt in (np.uint16, np.int32, np.float64))
    ranges.argtypes = [ctypes.c_int, u16, u16, u16, u16, f64, f64]
    ranges.restype = None
    scan.argtypes = [ctypes.c_int, u16, i32, u16, u16, u16, u16, f64, f64, i32, i32]
    scan.restype = ctypes.c_int
    return scan, ranges


class FastDepthAdapter(DepthAdapter):
    """Same inputs, output, sampling and diagnostics as DepthAdapter."""

    def __init__(self, cfg, profile, *, require_native=False):
        super().__init__(cfg, profile)
        self._scan = None
        try:
            scan, ranges = _load_scan()
        except (OSError, AttributeError):
            if require_native:
                raise
            return

        n = self._order.size
        # Unusual numerical scales can overflow even for pixels replaced by
        # [0,0,1] in the reference. Keep that path for degenerate calibrations.
        h, w = self.color_shape
        self._params = np.concatenate((
            self._tdc, self._abc, self._ref_r.ravel(), self._ref_t, self._roi,
            [self._lo, self._hi, self.kc[0, 0], self.kc[1, 1],
             self.kc[0, 2], self.kc[1, 2], w, h]))
        if (n > np.iinfo(np.int32).max or self._abc[0] < 1e-12
                or not np.all(np.abs(self._params) < 1e12)
                or not np.all(np.abs(self._rays) < 1e12)):
            if require_native:
                raise ValueError("unsupported native D435 projection range")
            return
        self._indices = self._order.astype(np.int32)
        # Same inclusive integer bounds as _interval. Preserve empty intervals
        # entirely outside the uint16 domain (clipping alone would admit 65535).
        if self._interval is None:
            self._lower = np.zeros(n, np.uint16)
            self._upper = np.full(n, 65535, np.uint16)
        else:
            lo, hi = self._interval
            self._lower = np.clip(lo, 0, 65535).astype(np.uint16)
            self._upper = np.clip(hi, 0, 65535).astype(np.uint16)
            self._upper[~((lo <= 65535) & (hi >= 0))] = 0
        self._inner_lo = np.ones(n, np.uint16)
        self._inner_hi = np.zeros(n, np.uint16)
        ranges(n, self._lower, self._upper, self._inner_lo, self._inner_hi,
               self._rays, self._params)
        self._scan = scan

    @property
    def native(self):
        return self._scan is not None

    def convert(self, depth_mm, rgb):
        # Delegate all malformed inputs and array subclasses to the original
        # validator. No pointers cross the ABI until shape and dtype agree.
        if (not self.native or type(depth_mm) is not np.ndarray
                or depth_mm.dtype != np.uint16 or depth_mm.shape != self.depth_shape
                or type(rgb) is not np.ndarray or rgb.dtype != np.uint8
                or rgb.shape != self.color_shape + (3,)):
            return super().convert(depth_mm, rgb)

        depth = np.require(depth_mm, requirements=["C", "A"])
        ids = np.empty(1024, np.int32)
        scanned = np.empty(1, np.int32)
        count = self._scan(depth.size, depth, self._indices, self._lower, self._upper,
                           self._inner_lo, self._inner_hi, self._rays, self._params, ids, scanned)
        if count < 0:
            return super().convert(depth_mm, rgb)
        if count < 1024:
            raise InsufficientPoints(count)

        # Keep NumPy's RGB ties-to-even, float64 matrix arithmetic, conversion
        # to float32 and luma median. Only these 1024 points need materializing.
        raw = depth.ravel()[self._indices[ids]]
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                xyz, u, v, valid = self._project(raw, self._rays[:, ids])
        except (FloatingPointError, ValueError):
            return super().convert(depth_mm, rgb)
        if len(valid) != 1024:
            return super().convert(depth_mm, rgb)
        colors = rgb[v.astype(np.intp), u.astype(np.intp)]
        points = np.column_stack((xyz.T, colors / 255.)).astype(np.float32)
        if not np.isfinite(points).all():
            raise ValueError("non-finite D435 output")
        return points, dict(valid_count=count, scanned_count=int(scanned[0]),
                            calibration_accepted=self._accepted,
                            rgb_median_8bit=float(np.median(colors @ [0.299, 0.587, 0.114])))
