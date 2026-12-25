"""Float32 physical replay with a CPU ring and pinned CUDA transfer batches."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, pairwise
from pathlib import Path
import os
from time import perf_counter_ns
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

import torch

from .basic_dynamics.world_model import WRIST_CONTEXT_DIM
from .codec import COMMAND_DIM, STATE_DIM
from .task_adapter import GRADED_MEMORY_DIM, HISTORY_KEYS, MEMORY_DIM, MEMORY_WIDTHS, PROGRESS_KEYS

if TYPE_CHECKING:
    from .wm_breakdown import WorldModelBreakdown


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
_FORMAT_VERSION = 2
_CHAIN_FIELDS = ("valid", "episode_id", "reference_cursor", "next_reference_cursor", "done", "terminated", "truncated")
# DEXGYM_REPLAY_THREADS=4: with the ring in host memory, read the fields of a world-model batch with that many threads, each field once and
# straight into pinned memory. The same batches, only sooner.
READ_THREADS = int(os.environ.get("DEXGYM_REPLAY_THREADS", 0))


class _ArchiveAlias(NamedTuple):
    name: str
    field: str
    columns: slice
    source: str
    source_columns: slice
    offset: int


_MEMORY_COLUMNS = {name: slice(start, stop) for name, (start, stop) in
                   zip((*PROGRESS_KEYS, *HISTORY_KEYS), pairwise(accumulate(MEMORY_WIDTHS, initial=0)), strict=True)}
_PREVIOUS_FINGER = _MEMORY_COLUMNS["previous_finger_q"]
_PREVIOUS_ACTION = _MEMORY_COLUMNS["previous_action"]
_SECOND_ACTION = _MEMORY_COLUMNS["previous_previous_action"]
_FINGER_COMMAND = slice(0, _PREVIOUS_FINGER.stop - _PREVIOUS_FINGER.start)
_ARCHIVE_ALIASES = (
    _ArchiveAlias("x1", "x1", slice(None), "x", slice(None), 1),
    _ArchiveAlias("aux", "aux", slice(None), "u", slice(-WRIST_CONTEXT_DIM, None), -1),
    _ArchiveAlias("previous_finger_q", "m", _PREVIOUS_FINGER, "u", _FINGER_COMMAND, -1),
    _ArchiveAlias("previous_previous_action", "m", _SECOND_ACTION, "m", _PREVIOUS_ACTION, -1),
)
_MEMORY_BASE_COLUMNS = (slice(0, _PREVIOUS_FINGER.start), slice(_PREVIOUS_FINGER.stop, _SECOND_ACTION.start))
if _SECOND_ACTION.stop < MEMORY_DIM:  # older actions of the wrist-frame observation, stored literally
    _MEMORY_BASE_COLUMNS += (slice(_SECOND_ACTION.stop, MEMORY_DIM),)


def _archive_base_fields(records):
    return (name for name in records if name not in {"x1", "aux", "m"})


def _row_shape(width, *batch):
    return (*batch, width) if width else batch


def _bit_values(storage, field, columns):
    return storage[field][..., columns].view(torch.int32)


def _archived_memory_columns(memory):
    if memory.shape[-1] >= GRADED_MEMORY_DIM:
        # The graded counter and any perception running state are stored literally.
        return (*_MEMORY_BASE_COLUMNS, slice(MEMORY_DIM, memory.shape[-1]))
    return _MEMORY_BASE_COLUMNS


def _archive_blocks(size, num_envs, steps_added, offset):
    """Neighbouring physical slots, including the ring wrap but excluding the chronological gap."""
    block_rows = max(1, 65536 // num_envs)
    boundary = (steps_added - (1 if offset > 0 else size)) % max(size, 1)
    for start in range(0, size, block_rows):
        stop = min(start + block_rows, size)
        rows = torch.arange(start, stop, device="cpu")
        yield slice(start, stop), (rows + offset).remainder(size), rows.ne(boundary)


def _pack_archive(records, steps_added, *, owns_storage):
    """Encode only bit-identical neighbours, with literal FP32 bit patterns for every exception."""
    size, num_envs = records["valid"].shape
    base = {key: records[key] if owns_storage else records[key].clone() for key in _archive_base_fields(records)}
    memory_parts = [_bit_values(records, "m", columns) for columns in _archived_memory_columns(records["m"])]
    base["m"] = torch.cat(memory_parts, dim=-1).view(torch.float32)
    aliases = {}
    for relation in _ARCHIVE_ALIASES:
        target = _bit_values(records, relation.field, relation.columns)
        source = _bit_values(records, relation.source, relation.source_columns)
        identical = torch.empty((size, num_envs), dtype=torch.bool, device="cpu")
        exceptions = []
        for rows, neighbours, eligible in _archive_blocks(size, num_envs, steps_added, relation.offset):
            measured = target[rows]
            shared = (measured == source.index_select(0, neighbours)).all(-1) & eligible[:, None]
            identical[rows].copy_(shared)
            exceptions.append(measured[~shared])
        literal = torch.cat(exceptions, dim=0) if exceptions else target.new_empty((0, target.shape[-1]))
        aliases[relation.name] = dict(identical=identical, literal=literal)
    return base, aliases


def _checked_archive_tensor(tensor, name, shape, dtype):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tensor.shape != shape:
        raise ValueError(f"Invalid replay checkpoint storage for {name}")
    return tensor


def _unpack_archive(base, aliases, records, steps_added):
    size, num_envs = records["valid"].shape
    for name in _archive_base_fields(records):
        destination = records[name]
        source = _checked_archive_tensor(base[name], name, destination.shape, destination.dtype)
        destination.copy_(source)
    archive_columns = _archived_memory_columns(records["m"])
    widths = [columns.stop - columns.start for columns in archive_columns]
    memory = _checked_archive_tensor(base["m"], "m.base", (size, num_envs, sum(widths)), torch.float32)
    for columns, source in zip(archive_columns, memory.view(torch.int32).split(widths, dim=-1), strict=True):
        _bit_values(records, "m", columns).copy_(source)

    for relation in _ARCHIVE_ALIASES:
        target = _bit_values(records, relation.field, relation.columns)
        source = _bit_values(records, relation.source, relation.source_columns)
        encoded = aliases[relation.name]
        identical = _checked_archive_tensor(encoded["identical"], relation.name + ".identical",
                                            (size, num_envs), torch.bool)
        count = identical.numel() - int(identical.sum())
        literal = _checked_archive_tensor(encoded["literal"], relation.name + ".literal",
                                          (count, target.shape[-1]), torch.int32)
        begin = 0
        for rows, neighbours, eligible in _archive_blocks(size, num_envs, steps_added, relation.offset):
            shared = identical[rows]
            if (shared & ~eligible[:, None]).any():
                raise ValueError(f"Replay archive alias crosses the chronological gap for {relation.name}")
            missing = ~shared
            stop = begin + int(missing.sum())
            values = source.index_select(0, neighbours)
            values[missing] = literal[begin:stop]
            target[rows].copy_(values)
            begin = stop


def _tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


class OnlineReplay:
    """Store complete Warp records by control tick and sample recent real trajectories.

    The collector supplies actual issued commands and the actual pre-reset following
    state. A valid terminal transition can supervise its last control interval. Both
    termination and truncation end a window, and a reset may never contribute future
    states from another episode. Dynamics training uses `mask` to identify valid
    positions in the sampled window.
    """

    def __init__(self, capacity, num_envs, device, *, seed=49, graded_penetration=False, gravity_ramp=None, assisted=False,
                 perception_width=0, domain=False):
        if capacity < 1 or num_envs < 1:
            raise ValueError("Replay capacity and environment count must be positive")
        self.capacity = capacity
        self.num_envs = num_envs
        self.train_end = num_envs
        self.graded_penetration = graded_penetration
        self.gravity_ramp = gravity_ramp
        self._fields = (_FIELDS | {"m": (GRADED_MEMORY_DIM, torch.float32)} if graded_penetration else _FIELDS)
        if perception_width:
            if not graded_penetration:
                raise ValueError("The perception running state follows the graded-penetration memory")
            self._fields = self._fields | {"m": (GRADED_MEMORY_DIM + perception_width, torch.float32)}
        self.perception_width = perception_width
        self.assisted = assisted
        if assisted:
            self._fields = self._fields | {"support_wrench": (6, torch.float32)}
        # Domain randomization stores each transition's world-model context.
        self.domain = domain
        if domain:
            from ..domain import HAND_CONTEXT_DIM
            from ..mdp import DOMAIN_FACTORS, TEACHER_OBS

            # The Teacher context appends the four randomization factors the policy observes.
            self._fields = self._fields | {"sim": (10 + HAND_CONTEXT_DIM + (DOMAIN_FACTORS if TEACHER_OBS else 0), torch.float32)}
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Physical replay supports CPU and CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        # Difficulty-adaptive replay: per-phase-bin acceptance weights in [0, 1] (CPU) and the prioritized share
        # for imagination starts (actor/critic) and world-model windows. None keeps uniform sampling.
        self.phase_weights = None
        self.phase_bin_width = 32
        self.phase_alpha = {True: 0., False: 0.}
        self.steps_added = 0
        self.sampled_wm_sequences = 0
        self.sampled_wm_positions = 0
        self.sampled_imagination_starts = 0
        self._valid_transitions = 0
        self._imagination_starts = 0
        self._row_counts = [(0, 0)] * capacity
        # DEXGYM_REPLAY_DEVICE=cuda keeps the ring in GPU memory (about 20 GB for 1000 x 4096) instead of host RAM.
        on_gpu = os.environ.get("DEXGYM_REPLAY_DEVICE") == "cuda" and self.device.type == "cuda"
        self.storage_device = self.device if on_gpu else torch.device("cpu")
        self._storage = self._allocate(capacity, num_envs, device=self.storage_device)
        self._readers = ThreadPoolExecutor(READ_THREADS, "replay") if READ_THREADS and self.storage_device.type == "cpu" else None
        self._free_staging = deque()
        self._pending = deque()
        if self.device.type == "cuda" and not on_gpu:
            self._free_staging.extend((self._allocate(num_envs, pin_memory=True), torch.cuda.Event())
                                      for _ in range(2))

    def _allocate(self, *batch, pin_memory=False, device="cpu"):
        return {name: torch.empty(_row_shape(width, *batch), device=device, dtype=dtype, pin_memory=pin_memory)
                for name, (width, dtype) in self._fields.items()}

    @property
    def size(self):
        """Number of retained batched control ticks."""
        return min(self.steps_added, self.capacity)

    @property
    def capacity_bytes(self):
        """Bytes in the CPU ring, excluding two small CUDA transfer rows."""
        row_bytes = sum((width or 1) * self._storage[name].element_size()
                        for name, (width, _) in self._fields.items())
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
        for name, (width, dtype) in self._fields.items():
            value = record[name]
            if value.shape != _row_shape(width, self.num_envs):
                raise ValueError(f"Replay field {name} has invalid shape {tuple(value.shape)}")
            if value.device.type != self.device.type or (self.device.index is not None and value.device != self.device):
                raise ValueError(f"Replay field {name} must be on the simulator device {self.device}")
            if value.dtype != dtype and name not in ("reference_cursor", "next_reference_cursor"):
                raise ValueError(f"Replay field {name} must have dtype {dtype}")
            if name in ("reference_cursor", "next_reference_cursor") and value.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Replay field {name} must contain integer cursor indices")
        if self.device.type == "cuda" and self.storage_device.type == "cpu":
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
        if self.device == self.storage_device:
            return batch
        return {name: (value if value.is_pinned() else value.pin_memory()).to(self.device, non_blocking=True)
                for name, value in batch.items()}

    def _read_window(self, fields, indices, available):
        """The mask and the fields of `sample`, read by several threads (the copies run outside Python's lock)."""
        flat, pinned = indices.flatten(), self.device.type == "cuda"

        def read(name):
            storage = self._storage[name].flatten(0, 1)
            value = torch.empty((len(flat), *storage.shape[1:]), dtype=storage.dtype, pin_memory=pinned)
            return torch.index_select(storage, 0, flat, out=value).reshape(*indices.shape, *storage.shape[1:])

        def read_masked(name):
            value = chain[name] if name in chain else read(name)
            width, dtype = self._fields[name]
            return value.masked_fill_(~mask.unsqueeze(-1) if width else ~mask, -1 if dtype in (torch.int32, torch.int64) else 0)

        chain = dict(zip(_CHAIN_FIELDS, self._readers.map(read, _CHAIN_FIELDS)))
        mask = self._chain_mask(chain, available)
        return {"mask": mask, **dict(zip(fields, self._readers.map(read_masked, fields)))}

    def _clip_window(self, indices, available):
        return self._chain_mask({name: self._take(name, indices) for name in _CHAIN_FIELDS}, available)

    @staticmethod
    def _chain_mask(row, available):
        mask = row["valid"] & available
        episode, cursor, next_cursor = row["episode_id"], row["reference_cursor"], row["next_reference_cursor"]
        stopped = row["done"] | row["terminated"] | row["truncated"]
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
            if self.phase_alpha[imagination] > 0 and self.phase_weights is not None:
                draw_count = min(2 * draw_count, 64 * batch)
            ids = torch.randint(population, (draw_count,), generator=self.generator).to(self.storage_device)
            indices = self._indices(ids)
            valid = self._take("valid", indices)
            if imagination:
                valid &= self._take("imagination_valid", indices)
            alpha = self.phase_alpha[imagination]
            if alpha > 0 and self.phase_weights is not None:
                # Rejection-sample toward difficult reference phases: accept with (1 - a) + a * w(phase).
                cursor = self._take("reference_cursor", indices).long()
                bins = cursor.div(self.phase_bin_width, rounding_mode="floor").clamp(0, len(self.phase_weights) - 1)
                accept = (1. - alpha) + alpha * self.phase_weights.to(bins.device)[bins]
                valid &= torch.rand(len(ids), generator=self.generator).to(accept.device) < accept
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
        accepted.append(ids[torch.randint(len(ids), (remaining,), generator=self.generator).to(ids.device)])
        return torch.cat(accepted)

    def sample(self, batch, window, *, timing: WorldModelBreakdown | None = None):
        """Sample fixed-width WM windows with prefix masks and same-environment commands.

        The optional recorder measures indexing, gathering, and transfer as separate stages.
        """
        if window < 1:
            raise ValueError("Replay window must be positive")
        if timing is not None:
            started_ns = perf_counter_ns()
        anchors = self._starts(batch)
        timeline = anchors[:, None] + torch.arange(window, device=anchors.device) * self.num_envs
        available = timeline < self.size * self.num_envs
        chronological = torch.where(available, timeline, anchors[:, None])
        indices = self._indices(chronological)
        if timing is not None:
            timing.mark_cpu_index(started_ns)
            started_ns = perf_counter_ns()
        result = {"env": anchors.remainder(self.num_envs)}
        fields = (*_WINDOW_FIELDS, "support_wrench") if self.assisted else _WINDOW_FIELDS
        if self.domain:
            fields = (*fields, "sim")
        if self._readers is not None:
            result.update(self._read_window(fields, indices, available))
        else:
            result["mask"] = mask = self._clip_window(indices, available)
            for name in fields:
                value = self._take(name, indices)
                width, dtype = self._fields[name]
                missing = -1 if dtype in (torch.int32, torch.int64) else 0
                result[name] = torch.where(mask.unsqueeze(-1) if width else mask, value, value.new_full((), missing))
        if self.gravity_ramp is not None:
            result["gravity_z"] = self.gravity_ramp.replay_z(
                chronological, first_control=self.steps_added - self.size, num_envs=self.num_envs)
        self.sampled_wm_sequences += batch
        self.sampled_wm_positions += int(result["mask"].sum())
        if timing is None:
            return self._transfer(result)
        timing.mark_cpu_gather_mask(started_ns)
        with timing.measure_pin_h2d(self.device):
            return self._transfer(result)

    def sample_starts(self, batch):
        """Sample valid current states with memory and one real pre-reset target for calibration."""
        anchors = self._starts(batch, imagination=True)
        indices = self._indices(anchors)
        result = {name: self._take(name, indices) for name in self._fields}
        result["env"] = anchors.remainder(self.num_envs)
        if self.gravity_ramp is not None:
            result["gravity_z"] = self.gravity_ramp.replay_z(
                anchors, first_control=self.steps_added - self.size, num_envs=self.num_envs)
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
            indices = torch.arange(start, stop, device=self.storage_device)
            batch = {name: self._take(name, indices) for name in (*_DYNAMICS_FIELDS, "safety_failure")}
            if self.assisted:
                batch["support_wrench"] = self._take("support_wrench", indices)
            if self.domain:
                batch["sim"] = self._take("sim", indices)
            batch["mask"] = self._take("valid", indices)
            batch["env"] = indices.remainder(self.num_envs)
            yield self._transfer(batch)

    def save(self, path, *, identity):
        """Atomically save the ring order and sampler RNG in the lossless compact format."""
        self.flush()
        path = Path(path)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        # torch.save writes the whole underlying storage. The packer owns copies of
        # active partial-ring base slices, so unused storage is never serialized.
        records = {name: tensor[:self.size].cpu() for name, tensor in self._storage.items()}
        owned = self.size == self.capacity or self.storage_device.type != "cpu"
        storage, aliases = _pack_archive(records, self.steps_added, owns_storage=owned)
        payload = dict(format_version=_FORMAT_VERSION, identity=identity, capacity=self.capacity,
                       num_envs=self.num_envs, steps_added=self.steps_added, sampler_state=self.generator.get_state(),
                       sampled_wm_sequences=self.sampled_wm_sequences, sampled_wm_positions=self.sampled_wm_positions,
                       sampled_imagination_starts=self.sampled_imagination_starts, storage=storage, aliases=aliases)
        if self.graded_penetration:
            payload["graded_penetration"] = True
        if self.perception_width:
            payload["perception_width"] = self.perception_width
        if self.domain:
            payload["domain"] = True
        try:
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def estimate_legacy_archive(path, *, sample_steps=32, sample_path=None):
        """Estimate compact size from a contiguous sample of an existing raw v1 archive.

        A memory-mapped read visits only the sample's retained physical states. Optional
        `sample_path` writes its serialized tensors for a representative zstd size check.
        The sample's raw payload projection corrects for its artificial endpoint.
        """
        if sample_steps < 2:
            raise ValueError("Replay size estimation requires at least two requested time samples")
        path = Path(path)
        if sample_path is not None and Path(sample_path).resolve() == path.resolve():
            raise ValueError("Replay sizing sample must be written to a separate file")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload["format_version"] != 1:
            raise ValueError("Archive size estimation expects an uncompressed format-1 replay")
        steps_added, capacity, num_envs = (payload[key] for key in ("steps_added", "capacity", "num_envs"))
        size = min(steps_added, capacity)
        if size < 1 or num_envs < 1:
            raise ValueError("Cannot estimate a replay without archived transitions")
        sampled = min(sample_steps, size)
        oldest = (steps_added - size) % size
        middle = (size - sampled) // 2
        indices = (oldest + middle + torch.arange(sampled, device="cpu")).remainder(size)
        sample = {}
        for name, (width, dtype) in _FIELDS.items():
            source = _checked_archive_tensor(payload["storage"][name], name, _row_shape(width, size, num_envs), dtype)
            sample[name] = source.index_select(0, indices)
        storage, aliases = _pack_archive(sample, sampled, owns_storage=True)
        if sample_path is not None:
            torch.save(dict(format_version=_FORMAT_VERSION, storage=storage, aliases=aliases), sample_path)
        sample_base = sum(_tensor_bytes(tensor) for tensor in storage.values())
        sample_payload = sample_base
        estimated_payload = sample_base * size // sampled
        relation_reports = {}
        for name, encoded in aliases.items():
            mask, literal = encoded["identical"], encoded["literal"]
            matches = int(mask.sum())
            opportunities = (sampled - 1) * num_envs
            match_rate = matches / opportunities if opportunities else 0.
            estimated_literals = size * num_envs - round(match_rate * (size - 1) * num_envs)
            literal_row_bytes = literal.shape[-1] * literal.element_size()
            sample_payload += _tensor_bytes(mask) + _tensor_bytes(literal)
            estimated_payload += size * num_envs * mask.element_size() + estimated_literals * literal_row_bytes
            relation_reports[name] = dict(sample_matches=matches, sample_neighbours=opportunities, match_rate=match_rate,
                                          sampled_literal_transitions=len(literal), literal_row_bytes=literal_row_bytes)
        return dict(format_version=_FORMAT_VERSION, retained_steps=size, num_envs=num_envs, sample_steps=sampled,
                    sample_chronological_start=middle, sample_packed_tensor_bytes=sample_payload,
                    estimated_packed_tensor_bytes=estimated_payload, legacy_raw_file_bytes=path.stat().st_size,
                    sample_serialized_bytes=Path(sample_path).stat().st_size if sample_path is not None else None,
                    relations=relation_reports)

    @classmethod
    def load(cls, path, *, device, identity):
        """Restore the exact physical ring and its independent CPU sampling generator."""
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload["format_version"] not in (1, _FORMAT_VERSION) or payload["identity"] != identity:
            raise ValueError("Replay checkpoint format or physical identity does not match this run")
        graded = payload.get("graded_penetration", False)
        if not isinstance(graded, bool) or (graded and payload["format_version"] != _FORMAT_VERSION):
            raise ValueError("Invalid graded penetration replay format")
        gravity_ramp = None
        if "gravity_curriculum" in identity:
            from .study_gravity import GravityRamp
            gravity_ramp = GravityRamp(**identity["gravity_curriculum"])
        assisted = isinstance(identity, dict) and bool(identity.get("round3", {}).get("assistance"))
        if assisted != ("support_wrench" in payload["storage"]):
            raise ValueError("Replay training support does not match its checkpoint identity")
        replay = cls(payload["capacity"], payload["num_envs"], device, graded_penetration=graded,
                     gravity_ramp=gravity_ramp, assisted=assisted,
                     perception_width=payload.get("perception_width", 0), domain=payload.get("domain", False))
        for count in ("steps_added", "sampled_wm_sequences", "sampled_wm_positions", "sampled_imagination_starts"):
            value = payload[count]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"Invalid replay checkpoint counter {count}")
            setattr(replay, count, value)
        retained = {name: value[:replay.size] for name, value in replay._storage.items()}
        if payload["format_version"] == 1:
            for name, destination in retained.items():
                source = _checked_archive_tensor(payload["storage"][name], name, destination.shape, destination.dtype)
                destination.copy_(source)
        else:
            _unpack_archive(payload["storage"], payload["aliases"], retained, replay.steps_added)
        for index in range(replay.size):
            replay._count_row(index)
        replay.generator.set_state(payload["sampler_state"])
        return replay
