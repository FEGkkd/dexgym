"""L4 Student for the unmodified Stage 1 asynchronous CPU physics pool.

Put the Stage 1 directory on sys.path before importing. For camera-tagged
jobs and a Student already on device, use

    runner = StudentRunner(student, pool.W * pool.K, device=device, jobs=jobs)
    results, frames, seconds = pool.run(jobs, lambda rows: runner(rows, pool.K))

Workers still calculate teacher labels and record raw geometry. Only the
parent process owns the camera and Student, on either CPU or CUDA.
"""
import numpy as np
import torch

from l4_common import clock_for, sensor_seed
from observer import Slots, policy_step
from pool import Pool, StudentRunner as _BaseRunner
from projector import D435

__all__ = ["Pool", "StudentRunner"]
_FIELDS = ("x", "geo", "obj", "goal")
_MODES = {"live", "freeze_cur", "freeze_tgt", "freeze_tgt_pos", "freeze_center"}


class StudentRunner(_BaseRunner):
    """One camera history and one GRU state per physical (worker, slot)."""

    def __init__(self, model, slots, device="cuda", replay=None, jobs=None, *, sensor=None):
        if replay is not None:
            raise ValueError("L4 CPU runner does not support replay interventions")
        jobs = list(jobs) if jobs is not None else []
        if slots < 1 or not jobs:
            raise ValueError("L4 requires positive capacity and jobs with camera metadata")
        if len({j["id"] for j in jobs}) != len(jobs):
            raise ValueError("expected unique job ids")
        for j in jobs:
            if j.get("mode", "live") not in _MODES:
                raise ValueError(f"unsupported L4 mode {j['mode']!r}")
        super().__init__(model, slots, device=device, jobs=jobs)
        # Retain the camera plan only. Snapshot rows can be large and arrive
        # through the worker's first payload, after its physical reset.
        self.clocks = {j["id"]: clock_for(j) for j in jobs}
        self.seeds = {j["id"]: sensor_seed(j) for j in jobs}
        self.warm = {j["id"]: int(j["camera"]["warm"]) for j in jobs}
        camera = (D435() if sensor is None else sensor).to(device).eval()
        # Slots allocates a ring for the largest history. Every used slot is
        # reset with its own clock before the first observation.
        longest = max(self.clocks.values(), key=lambda c: c.history)
        self.stream = Slots(camera, None, "L4", [0] * slots, [longest] * slots)
        self.active = [None] * slots
        self.K = None

    def _step(self, ids, rows, *, live):
        """Advance only the listed slots, including GRU on repeated frames."""
        x, geo, obj, goal = (
            torch.as_tensor(np.stack([r[key] for r in rows]), dtype=torch.float32, device=self.dev)
            for key in _FIELDS
        )
        cloud = self.stream.observe(geo, obj, ids)["cloud"]
        # Camera padding stays outside the fixed grid. Never fill missing
        # points with template geometry. freeze_center is identity in W.
        if live:
            for i, (slot, row) in enumerate(zip(ids, rows)):
                mode = self.mode[row["job"]]
                if mode in ("live", "freeze_center"):
                    continue
                if mode == "freeze_cur":
                    field = cloud[i]
                elif mode == "freeze_tgt":
                    field = goal[i]
                else:  # freeze_tgt_pos retains this step's reference rotation.
                    field = goal[i, :3]
                if row["k"] == 0:
                    self.first[slot] = field.clone()
                else:
                    field.copy_(self.first[slot])
        idx = torch.as_tensor(ids, device=self.dev)
        actions, h = policy_step(self.m, x[:, None], goal[:, None], cloud[:, None],
                                 self.h.index_select(1, idx))
        self.h.index_copy_(1, idx, h.float())
        return actions[:, 0]

    def _reset(self, starts):
        warm = {}
        for slot, row in starts:
            job = row["job"]
            count = self.warm[job]
            prefix = row.get("warm")
            if (prefix is None and count) or (prefix is not None and
                    any(len(prefix[k]) != count for k in _FIELDS)):
                raise ValueError(f"job {job} expected {count} camera/GRU warm rows")
            self.stream.reset(slot, self.seeds[job], self.clocks[job])
            self.active[slot] = job
            self.first.pop(slot, None)
            if count:
                warm[slot] = prefix
        self.h[:, [slot for slot, _ in starts]] = 0.
        self.warmups += len(warm)
        # The first recorded row is time zero. A shorter prefix must not
        # receive extra frames while other restarts finish warming up.
        for t in range(max((len(p["x"]) for p in warm.values()), default=0)):
            ids = [slot for slot, p in warm.items() if t < len(p["x"])]
            rows = [{k: warm[slot][k][t] for k in _FIELDS} for slot in ids]
            self._step(ids, rows, live=False)

    @torch.inference_mode()
    def __call__(self, entries, K):
        if not entries:
            return {}
        if K < 1 or self.K not in (None, K):
            raise ValueError("expected a fixed positive pool.K")
        self.K = K
        keys, rows = zip(*entries)
        ids = [w * K + s for w, s in keys]
        if (len(set(ids)) != len(ids) or any(w < 0 or not 0 <= s < K for w, s in keys)
                or max(ids) >= len(self.active)):
            raise ValueError("invalid or duplicate CPU pool slot")
        starts = []
        for slot, row in zip(ids, rows):
            job, k = row["job"], row["k"]
            if job not in self.clocks:
                raise ValueError(f"unregistered L4 job {job}")
            if k == 0:
                starts.append((slot, row))
            elif "warm" in row or self.active[slot] != job or self.stream.times[slot] != self.warm[job] + k:
                raise ValueError(f"out-of-order L4 input for slot {slot}, job {job}, step {k}")
        if starts:
            self._reset(starts)
        a = self._step(ids, rows, live=True).float().cpu().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError("non-finite L4 Student action")
        return dict(zip(keys, a))
