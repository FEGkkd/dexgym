"""A real Cube1 rollout buffer with opt-in full-control wrench labels."""

import torch

from ..replay import CubeReplay, PhysicalReplayEnv
from .wrench_collection import SubstepWrenchCollector


def valid_reference_ranges(cursor, ranges, reserve=0):
    inside = torch.zeros_like(cursor, dtype=torch.bool)
    for lower, upper in ranges:
        inside |= (cursor >= lower) & (cursor + reserve < upper)
    return inside


class WrenchReplayEnv(PhysicalReplayEnv):
    def __init__(self, physical, reference_ranges, *, debug_worlds=(), keep_substep_state=True,
                 keep_critic_context=False):
        super().__init__(physical)
        self.wrenches = SubstepWrenchCollector(physical, debug_worlds=debug_worlds)
        self.reference_ranges = tuple(tuple(row) for row in reference_ranges)
        self.keep_substep_state = keep_substep_state
        self.keep_critic_context = keep_critic_context
        self.policy_version = 0

    def step(self, action):
        with self.wrenches.capture():
            observation, reward, terminal, truncated, info = super().step(action)
        record = self.wrenches.result()
        measured = self.transition
        fields = measured["replay_fields"]
        edge = ~valid_reference_ranges(fields["next_reference_cursor"], self.reference_ranges, reserve=1)
        boundary = edge & ~terminal & ~truncated
        truncated = truncated | boundary
        fields["truncated"] = truncated
        fields["split_boundary"] = boundary
        wrench_valid = record.valid & measured["valid"][:, None]
        fields.update(
            wrench_valid=wrench_valid,
            hand_wrench_world=record.hand_wrench_world,
            other_wrench_world=record.other_wrench_world,
            contact_mode=record.contact_mode.to(torch.uint8),
            region_wrench_world=record.region_wrench_world,
            region_normal_load_n=record.region_normal_load_n,
        )
        step = record.dt_s[..., None, None]
        impulse = torch.where(wrench_valid[..., None, None], step * record.hand_wrench_world, 0.).sum(1)
        fields["hand_linear_impulse"] = impulse[..., :3]
        fields["hand_angular_impulse"] = impulse[..., 3:]
        if self.keep_substep_state:
            for name in ("object_pose_before", "object_pose_after", "object_twist_before", "object_twist_after",
                         "object_com_world_m", "time_before_s", "dt_s"):
                fields[name] = getattr(record, name)
        if self.keep_critic_context:
            fields["policy_version"] = torch.full_like(fields["episode_id"], self.policy_version)
            fields["pre_reset_observation"] = info["terminal_observation"]
        return observation, reward, terminal, truncated, info


class PhysicalWindowMix:
    """Sample a fixed quota of real windows from independently retained buffers."""

    SUPERVISION_KEYS = ("x", "x1", "u", "c", "push", "contact", "terminated", "mask",
                        "importance", "full_step", "safety_failure", "aux", "env")

    def __init__(self, pools, generator, *, segments, device):
        self.pools = tuple(pools)
        self.generator = generator
        self.segments = segments
        self.device = torch.device(device)

    def sample(self, batch, window):
        from .losses import group_wrench_targets

        chunks = []
        total = 0
        for index, (pool, share) in enumerate(self.pools):
            count = round(batch * share) if index < len(self.pools) - 1 else batch - total
            if count <= 0:
                continue
            total += count
            data = pool.sample(count, window, split="train", generator=self.generator)
            rows = {name: data[name].to(self.device) for name in self.SUPERVISION_KEYS}
            # Physics context is fixed for this scene. All source buffers may
            # have different world counts, so don't use their lane as a new index.
            rows["env"] = torch.zeros_like(rows["env"])
            shape = (*rows["mask"].shape, self.segments, 2)
            if "hand_wrench_world" in data:
                force = data["hand_wrench_world"].to(self.device)
                valid = data["wrench_valid"].to(self.device)
                mode = data["contact_mode"].to(self.device).long()
                hands = torch.stack(((mode & 1) > 0, (mode & 2) > 0), -1)
                target, available, contact = group_wrench_targets(
                    force, valid, segments=self.segments, contact_10=hands
                )
            else:
                target = rows["x"].new_zeros((*shape, 6))
                available = torch.zeros(shape, dtype=torch.bool, device=self.device)
                contact = rows["x"].new_zeros(shape)
            rows.update(wrench_target=target, wrench_available=available, wrench_contact=contact)
            chunks.append(rows)
        return {name: torch.cat(tuple(chunk[name] for chunk in chunks)) for name in chunks[0]}


def load_wrench_replay(path, build_physics, *, storage_device):
    # The serialized header also fixes the source lane count and scene identity.
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    identity = payload["identity"]
    physics = build_physics(int(identity["num_envs"]))
    del payload
    return CubeReplay.load(path, physics, identity=identity, storage_device=storage_device), identity
