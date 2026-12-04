"""Float32 physical replay with a CPU ring and pinned CUDA transfer batches."""

from collections import deque
from pathlib import Path
from uuid import uuid4

import torch

from .basic_dynamics.world_model import WRIST_CONTEXT_DIM
from .codec import COMMAND_DIM, STATE_DIM
from .task_adapter import MEMORY_DIM


_FIELDS = {
    "x": (STATE_DIM, torch.float32),
    "x1": (STATE_DIM, torch.float32),
    "u": (COMMAND_DIM, torch.float32),
    "aux": (WRIST_CONTEXT_DIM, torch.float32),
    "m": (MEMORY_DIM, torch.float32),
    "reward": (0, torch.float32),
    "valid": (0, torch.bool),
    "done": (0, torch.bool),
    "terminated": (0, torch.bool),
    "truncated": (0, torch.bool),
    "safety_failure": (0, torch.bool),
    "imagination_valid": (0, torch.bool),
    "episode_id": (0, torch.int64),
    "reference_cursor": (0, torch.int32),
    "next_reference_cursor": (0, torch.int32),
}
_DYNAMICS_FIELDS = ("x", "x1", "u", "aux")
_WINDOW_FIELDS = (*_DYNAMICS_FIELDS, "reward", "done", "terminated", "truncated", "safety_failure",
                  "episode_id", "reference_cursor", "next_reference_cursor")
_FORMAT_VERSION = 1


def _row_shape(width, *batch):
    return (*batch, width) if width else batch


class OnlineReplay:
    """Store complete Warp records by control tick and sample recent real trajectories.

    The collector supplies actual issued commands and the actual pre-reset following
    state. A valid terminal transition can supervise its last control interval. Both
    termination and truncation end a window, and a reset may never contribute future
    states from another episode. Dynamics training uses `mask` to identify valid
    positions in the sampled window.
    """

    def __init__(self, capacity, num_envs, device, *, seed=49):
        if capacity < 1 or num_envs < 1:
            raise ValueError("Replay capacity and environment count must be positive")
        self.capacity = capacity
        self.num_envs = num_envs
        self.train_end = num_envs
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Physical replay supports CPU and CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.steps_added = 0
        self.sampled_wm_sequences = 0
        self.sampled_wm_positions = 0
        self.sampled_imagination_starts = 0
        self._valid_transitions = 0
        self._imagination_starts = 0
        self._row_counts = [(0, 0)] * capacity
        self._storage = self._allocate(capacity, num_envs)
        self._free_staging = deque()
        self._pending = deque()
        if self.device.type == "cuda":
            self._free_staging.extend((self._allocate(num_envs, pin_memory=True), torch.cuda.Event())
                                      for _ in range(2))

    @staticmethod
    def _allocate(*batch, pin_memory=False):
        return {name: torch.empty(_row_shape(width, *batch), device="cpu", dtype=dtype, pin_memory=pin_memory)
                for name, (width, dtype) in _FIELDS.items()}

    @property
    def size(self):
        """Number of retained batched control ticks."""
        return min(self.steps_added, self.capacity)

    @property
    def capacity_bytes(self):
        """Bytes in the CPU ring, excluding two small CUDA transfer rows."""
        row_bytes = sum((width or 1) * self._storage[name].element_size()
                        for name, (width, _) in _FIELDS.items())
        return self.capacity * self.num_envs * row_bytes

    def counts(self):
        """Return exact retained and cumulative sampler counts."""
        self.flush()
        return dict(retained_steps=self.size, retained_transitions=self.size * self.num_envs,
                    valid_transitions=self._valid_transitions, imagination_starts=self._imagination_starts,
                    added_control_steps=self.steps_added, sampled_wm_sequences=self.sampled_wm_sequences,
                    sampled_wm_positions=self.sampled_wm_positions,
                    sampled_imagination_starts=self.sampled_imagination_starts)

    def _store_row(self, index, row):
        for name, destination in self._storage.items():
            destination[index].copy_(row[name])
        self._count_row(index)

    def _count_row(self, index):
        valid = self._storage["valid"][index]
        starts = valid & self._storage["imagination_valid"][index]
        valid_count, start_count = int(valid.sum()), int(starts.sum())
        previous_valid, previous_starts = self._row_counts[index]
        self._valid_transitions += valid_count - previous_valid
        self._imagination_starts += start_count - previous_starts
        self._row_counts[index] = valid_count, start_count

    def _flush_one(self):
        index, staging, event = self._pending.popleft()
        event.synchronize()
        self._store_row(index, staging)
        self._free_staging.append((staging, event))

    def flush(self):
        while self._pending:
            self._flush_one()

    @torch.no_grad()
    def add(self, record):
        """Append one vectorized physical control tick before environment resets."""
        index = self.steps_added % self.capacity
        for name, (width, dtype) in _FIELDS.items():
            value = record[name]
            if value.shape != _row_shape(width, self.num_envs):
                raise ValueError(f"Replay field {name} has invalid shape {tuple(value.shape)}")
            if value.device.type != self.device.type or (self.device.index is not None and value.device != self.device):
                raise ValueError(f"Replay field {name} must be on the simulator device {self.device}")
            if value.dtype != dtype and name not in ("reference_cursor", "next_reference_cursor"):
                raise ValueError(f"Replay field {name} must have dtype {dtype}")
            if name in ("reference_cursor", "next_reference_cursor") and value.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Replay field {name} must contain integer cursor indices")
        if self.device.type == "cuda":
            if not self._free_staging:
                self._flush_one()
            staging, event = self._free_staging.popleft()
            for name, destination in staging.items():
                value = record[name].to(dtype=destination.dtype)
                destination.copy_(value, non_blocking=True)
            event.record(torch.cuda.current_stream(record["x"].device))
            self._pending.append((index, staging, event))
        else:
            self._store_row(index, record)
        self.steps_added += 1

    def _indices(self, ids):
        chronological_row, env = ids.div(self.num_envs, rounding_mode="floor"), ids.remainder(self.num_envs)
        first = max(self.steps_added - self.capacity, 0)
        ring_row = (first + chronological_row).remainder(self.capacity)
        return ring_row * self.num_envs + env

    def _take(self, field, ids):
        storage = self._storage[field].flatten(0, 1)
        flat = storage.index_select(0, ids.flatten())
        return flat.reshape(*ids.shape, *storage.shape[1:])

    def _transfer(self, batch):
        if self.device.type == "cpu":
            return batch
        return {name: value.pin_memory().to(self.device, non_blocking=True) for name, value in batch.items()}

    def _clip_window(self, indices, available):
        mask = self._take("valid", indices) & available
        episode = self._take("episode_id", indices)
        cursor = self._take("reference_cursor", indices)
        next_cursor = self._take("next_reference_cursor", indices)
        stopped = (self._take("done", indices) | self._take("terminated", indices)
                   | self._take("truncated", indices))
        mask[:, 1:] &= ((episode[:, 1:] == episode[:, :1]) & ~stopped[:, :-1]
                        & (cursor[:, 1:] == next_cursor[:, :-1]))
        return mask.cumprod(dim=1, dtype=torch.int8).bool()

    def _starts(self, batch, *, imagination=False):
        if batch < 1:
            raise ValueError("Replay sample count must be positive")
        self.flush()
        population = self.size * self.num_envs
        eligible_count = self._imagination_starts if imagination else self._valid_transitions
        if not eligible_count:
            raise RuntimeError("No eligible real physical replay transitions")
        accepted = []
        remaining = batch
        for _ in range(4):
            draw_count = min(max(remaining, 2 * remaining * population // eligible_count), 32 * batch)
            ids = torch.randint(population, (draw_count,), generator=self.generator)
            indices = self._indices(ids)
            valid = self._take("valid", indices)
            if imagination:
                valid &= self._take("imagination_valid", indices)
            take = ids[valid][:remaining]
            accepted.append(take)
            remaining -= len(take)
            if remaining == 0:
                return torch.cat(accepted)

        # Rare recovery path for a very sparse set of valid collection starts.
        valid = self._storage["valid"][:self.size]
        if imagination:
            valid = valid & self._storage["imagination_valid"][:self.size]
        ring_row, env = valid.nonzero(as_tuple=True)
        first = max(self.steps_added - self.capacity, 0)
        ids = (ring_row - first).remainder(self.capacity) * self.num_envs + env
        accepted.append(ids[torch.randint(len(ids), (remaining,), generator=self.generator)])
        return torch.cat(accepted)

    def sample(self, batch, window):
        """Sample fixed-width WM windows with prefix masks and same-environment commands."""
        if window < 1:
            raise ValueError("Replay window must be positive")
        anchors = self._starts(batch)
        timeline = anchors[:, None] + torch.arange(window) * self.num_envs
        available = timeline < self.size * self.num_envs
        indices = self._indices(torch.where(available, timeline, anchors[:, None]))
        mask = self._clip_window(indices, available)
        result = {"env": anchors.remainder(self.num_envs), "mask": mask}
        for name in _WINDOW_FIELDS:
            value = self._take(name, indices)
            width, dtype = _FIELDS[name]
            missing = -1 if dtype in (torch.int32, torch.int64) else 0
            result[name] = torch.where(mask.unsqueeze(-1) if width else mask, value, value.new_full((), missing))
        self.sampled_wm_sequences += batch
        self.sampled_wm_positions += int(mask.sum())
        return self._transfer(result)

    def sample_starts(self, batch):
        """Sample valid current states with memory and one real pre-reset target for calibration."""
        anchors = self._starts(batch, imagination=True)
        indices = self._indices(anchors)
        result = {name: self._take(name, indices) for name in _FIELDS}
        result["env"] = anchors.remainder(self.num_envs)
        self.sampled_imagination_starts += batch
        return self._transfer(result)

    def prefill_batches(self, batch_size=8192):
        """Visit each new prefill transition once, preserving the physical mask."""
        if batch_size < 1:
            raise ValueError("Replay normalization batch size must be positive")
        self.flush()
        if self.steps_added > self.capacity:
            raise ValueError("Initial replay prefills must remain in the ring until normalization")
        for start in range(0, self.size * self.num_envs, batch_size):
            stop = min(start + batch_size, self.size * self.num_envs)
            indices = torch.arange(start, stop)
            batch = {name: self._take(name, indices) for name in (*_DYNAMICS_FIELDS, "safety_failure")}
            batch["mask"] = self._take("valid", indices)
            batch["env"] = indices.remainder(self.num_envs)
            yield self._transfer(batch)

    def save(self, path, *, identity):
        """Atomically save the physical ring order, sampler RNG, and exact float32 data."""
        self.flush()
        path = Path(path)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        # torch.save writes each source storage in full, including the view's unused tail.
        # Clone only partially filled rings so serialization never leaks uninitialized data.
        storage = (self._storage if self.size == self.capacity
                   else {key: value[:self.size].clone() for key, value in self._storage.items()})
        payload = dict(format_version=_FORMAT_VERSION, identity=identity, capacity=self.capacity,
                       num_envs=self.num_envs, steps_added=self.steps_added, sampler_state=self.generator.get_state(),
                       sampled_wm_sequences=self.sampled_wm_sequences, sampled_wm_positions=self.sampled_wm_positions,
                       sampled_imagination_starts=self.sampled_imagination_starts, storage=storage)
        try:
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, device, identity):
        """Restore the exact physical ring and its independent CPU sampling generator."""
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload["format_version"] != _FORMAT_VERSION or payload["identity"] != identity:
            raise ValueError("Replay checkpoint format or physical identity does not match this run")
        replay = cls(payload["capacity"], payload["num_envs"], device)
        for count in ("steps_added", "sampled_wm_sequences", "sampled_wm_positions", "sampled_imagination_starts"):
            value = payload[count]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid replay checkpoint counter {count}")
            setattr(replay, count, value)
        for name, (width, dtype) in _FIELDS.items():
            source = payload["storage"][name]
            if source.shape != _row_shape(width, replay.size, replay.num_envs) or source.dtype != dtype:
                raise ValueError(f"Invalid replay checkpoint storage for {name}")
            replay._storage[name][:replay.size].copy_(source)
        for index in range(replay.size):
            replay._count_row(index)
        replay.generator.set_state(payload["sampler_state"])
        return replay
