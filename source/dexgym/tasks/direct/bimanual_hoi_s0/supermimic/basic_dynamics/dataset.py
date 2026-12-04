"""Causal windows from sealed physical runs. Dynamics inputs and labels keep separate roles."""

from hashlib import sha256
import json
from pathlib import Path

import torch


HORIZONS = (1, 2, 4, 8, 16, 32)
FEATURES = ("x", "x1", "u", "aux")
METADATA = ("episode_id", "cursor", "behavior", "distribution", "contact_mode",
            "current_contact_mode", "current_contact_known", "end_contact_mode",
            "contact_label_valid", "contact_events", "penetration_m", "task_failure",
            "command_infeasible")
LINKS = ("valid", "done", "episode_id")


def digest(path):
    with Path(path).open("rb") as source:
        return sha256_file(source)


def sha256_file(stream):
    hashed = sha256()
    for block in iter(lambda: stream.read(8 * 2**20), b""):
        hashed.update(block)
    return hashed.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def valid_prefix(valid, done, episode):
    """Given arbitrary B×T windows, retain the last valid physical step before reset."""
    enters = torch.cat((torch.ones_like(valid[:, :1]),
                        ~done[:, :-1] & (episode[:, 1:] == episode[:, :-1])), dim=1)
    return ((valid & enters).to(torch.uint8).cumprod(dim=1) != 0)


class PhysicalRun:
    def __init__(self, root, split, device):
        root = Path(root)
        self.root = root
        self.manifest_sha256 = digest(root / "manifest.json")
        meta = self.meta = read_json(root / "manifest.json")
        if meta["schema_version"] != 1 or meta["status"] != "PASS" or meta["split"] != split:
            raise ValueError(f"Unsealed or wrong-split physical replay: {root}")
        if not meta["shards"]:
            raise ValueError(f"No acquired controls in {root}")
        self.lanes = meta["lane_count"]
        self.steps = sum(s["steps"] for s in meta["shards"])
        self.valid_count = int(meta["valid_transitions"])
        self.data = {}
        self.sim = None
        received = 0
        actual = 0
        core = tuple(dict.fromkeys((*FEATURES, *LINKS, *METADATA)))
        for entry in meta["shards"]:
            filename = root / entry["file"]
            if entry["first_tick"] != received or digest(filename) != entry["sha256"]:
                raise ValueError(f"Wrong shard order or bytes: {filename}")
            payload = torch.load(filename, map_location="cpu", weights_only=True)
            if (payload["split"] != split or payload["run_id"] != meta["run_id"]
                    or payload["first_tick"] != received):
                raise ValueError(f"Wrong physical lineage: {filename}")
            shard = payload["data"]
            size = (entry["steps"], self.lanes)
            for name in core:
                values = shard[name]
                if values.shape[:2] != size:
                    raise ValueError(f"Wrong tensor dimensions for {name}: {filename}")
                if name not in self.data:
                    self.data[name] = torch.empty((self.steps, *values.shape[1:]),
                                                  dtype=values.dtype, device=device)
                self.data[name][received:received + size[0]].copy_(values)
            if self.sim is None:
                self.sim = shard["sim"].to(device)
            elif not torch.equal(shard["sim"], self.sim.cpu()):
                raise ValueError("Physics context changes within a fixed-context run")
            actual += int(shard["valid"].sum())
            received += size[0]
            del payload, shard
        if actual != self.valid_count or self.sim.shape != (self.lanes, 10):
            raise ValueError("Replay counts or physics context differ from acquisition receipt")
        self.start_ids = self.data["valid"].reshape(-1).nonzero().flatten()
        self.device = torch.device(device)

    def windows(self, starts, horizon, *, metadata=False):
        lane = starts % self.lanes
        tick = starts // self.lanes
        desired = tick[:, None] + torch.arange(horizon, device=self.device)
        rows = desired.clamp_max(self.steps - 1)
        names = (*FEATURES, *LINKS, *METADATA) if metadata else (*FEATURES, *LINKS)
        window = {k: self.data[k][rows, lane[:, None]] for k in dict.fromkeys(names)}
        valid = window["valid"] & (desired < self.steps)
        window["mask"] = valid_prefix(valid, window["done"], window["episode_id"])
        window["sim"] = self.sim[lane]
        window["start_id"] = starts
        if not metadata:
            for name in LINKS:
                del window[name]
        return window


class ReplayDataset:
    """Keep the sealed runs distinct and sample initial controls uniformly across runs."""

    def __init__(self, roots, split, device):
        self.split, self.device = split, torch.device(device)
        self.runs = [PhysicalRun(root, split, self.device) for root in roots]
        if not self.runs:
            raise ValueError(f"Expected at least one {split} physical release")
        self.receipts = [{**{k: run.meta[k] for k in ("run_id", "seed", "reference_sha256", "scene_sha256",
                                                     "split_manifest_sha256", "episode_prefix")},
                          "manifest_sha256": run.manifest_sha256, "valid_transitions": run.valid_count}
                         for run in self.runs]
        self.cumulative = [0]
        for run in self.runs:
            self.cumulative.append(self.cumulative[-1] + run.valid_count)
        if not self.cumulative[-1]:
            raise ValueError(f"No valid {split} controls")
        if len({r["episode_prefix"] for r in self.receipts}) != len(self.runs):
            raise ValueError("Duplicate episode lineage")
        for key in ("reference_sha256", "scene_sha256", "split_manifest_sha256"):
            if len({r[key] for r in self.receipts}) > 1:
                raise ValueError(f"Different collection contracts across runs for {key}")

    def windows(self, indices, horizon, *, metadata=False):
        # Index partitioning stays on CPU and only the selected starts move to the GPU.
        sections = []
        for j, run in enumerate(self.runs):
            low, high = self.cumulative[j:j + 2]
            positions = torch.where((indices >= low) & (indices < high))[0]
            if not len(positions):
                continue
            selected = (indices[positions] - low).to(self.device)
            window = run.windows(run.start_ids[selected], horizon, metadata=metadata)
            if metadata:
                window["run_id"] = torch.full_like(window["start_id"], run.meta["run_id"])
            sections.append((positions, window))
        if len(sections) == 1:
            return sections[0][1]
        order = torch.cat([p for p, _ in sections]).argsort().to(self.device)
        return {name: torch.cat([w[name] for _, w in sections])[order]
                for name in sections[0][1]}

    def training_batch(self, batch, horizon, generator):
        if len(self.runs) == 1:
            indices = torch.randint(self.cumulative[-1], (batch,), device=self.device, generator=generator)
            return self.runs[0].windows(self.runs[0].start_ids[indices], horizon)
        indices = torch.randint(self.cumulative[-1], (batch,), generator=generator)
        return self.windows(indices, horizon)

    def fit_batches(self, count, batch, seed):
        if self.split != "train":
            raise ValueError("A held-out release cannot fit model normalization")
        generator = torch.Generator().manual_seed(seed)
        starts = torch.randperm(self.cumulative[-1], generator=generator)[:count]
        for subset in starts.split(batch):
            yield self.windows(subset, 1) | {"split": self.split}

    def fixed_windows(self, count, horizon, seed):
        generator = torch.Generator().manual_seed(seed)
        starts = torch.randperm(self.cumulative[-1], generator=generator)[:count]
        return self.windows(starts, horizon, metadata=True)


def check_isolation(*datasets):
    all_receipts = [r for data in datasets for r in data.receipts]
    for key in ("reference_sha256", "scene_sha256", "split_manifest_sha256"):
        if len({r[key] for r in all_receipts}) != 1:
            raise ValueError(f"Physical splits disagree on {key}")
    if len({r["episode_prefix"] for r in all_receipts}) != len(all_receipts):
        raise ValueError("Physical splits share an episode lineage")
    ranges = []
    for dataset in datasets:
        ranges.append({k for run in dataset.runs for lo, hi in run.meta["reference_ranges"]
                       for k in range(lo, hi)})
    for i, first in enumerate(ranges):
        if any(first & second for second in ranges[i + 1:]):
            raise ValueError("Physical splits share reference frames")
