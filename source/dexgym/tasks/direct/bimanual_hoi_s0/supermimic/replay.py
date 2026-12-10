"""Executed Cube1 physics evidence and episode-disjoint SuperMimic replay."""

from math import isclose
from pathlib import Path

import torch

from ...wholebody_s05.v1.learning.replay import CausalReplayBuffer
from ..mdp import (Command, CONTROL_DT, _finite_contacts, _finite_state, contact_termination_mask,
                   hand_object_penetration_failure)
from ..physics.contract import SUBSTEPS
from .codec import CommandCodec, StateCodec


class PhysicalReplayEnv:
    """Expose the V1-D solver to the shared Engine, including measured pre-reset output."""

    reset_returns_full_batch = True

    def __init__(self, physical_env):
        if not isclose(float(physical_env.model.opt.timestep) * SUBSTEPS, CONTROL_DT, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Replay requires the frozen physical and control timestep")
        self.physical_env = physical_env
        self.device = physical_env.device
        self.num_envs = physical_env.num_envs
        self.lanes = torch.arange(self.num_envs, device=self.device)
        self._episode = torch.full_like(self.lanes, -1)
        self._auto_reset = torch.zeros_like(self.lanes, dtype=torch.bool)
        self.behavior_id = torch.full_like(self.lanes, -1)
        self.common_step_counter = 0
        self.transition = {}
        self._observation = None
        self._codec = CommandCodec()
        self._batch = physical_env.batch
        self._step = self._batch.step
        self._batch.step = self._record_solve
        native = self.device.type == "cpu"
        if not native:
            import warp as wp
            with self._batch.stream():
                self._time = wp.to_torch(self._batch.data.time).reshape(-1)
                self._effort = wp.to_torch(self._batch.data.qfrc_actuator)

    @property
    def episode_id(self):
        return self._episode * self.num_envs + self.lanes

    def _clock(self):
        if self.device.type == "cpu":
            return torch.tensor([x.time for x in self._batch.physics.data], dtype=torch.float64)
        return self._time.clone()

    def _record_solve(self, command):
        start = self._clock()
        contact = self._step(command)
        self._elapsed = self._clock() - start
        if self.device.type == "cpu":
            final = self._batch.physics.read_state()
            self._applied = Command(torch.as_tensor(final.applied_finger_command, dtype=torch.float32),
                                    torch.as_tensor(final.prescribed_wrist_pose, dtype=torch.float32))
            self._actuator_force = torch.as_tensor(final.actuator_force, dtype=torch.float32)
        else:
            self._applied = Command(self._batch.ctrl[:, self._batch._actuator_ids],
                                    self._batch._previous_wrist.clone())
            self._actuator_force = self._effort[:, self._batch._finger_qvel]
        return contact

    def reset(self, env_ids=None):
        if env_ids is None:
            self._observation = self.physical_env.reset()
            self._episode += 1
        else:
            mask = torch.zeros_like(self._auto_reset)
            mask[env_ids] = True
            mask &= ~self._auto_reset
            if bool(mask.any()):
                self._observation = self.physical_env.reset(mask=mask)
                self._episode += mask
        self._auto_reset.zero_()
        return {"policy": self._observation}, {}

    def step(self, action):
        env = self.physical_env
        episode = self.episode_id
        cursor = env.progress.cursor
        step = env.step(action, auto_reset=True)
        transition, contact, decoded = step.transition, step.contacts, step.action
        with self._batch.stream():
            numerical = (~_finite_state(step.state) | ~_finite_contacts(contact) | contact.solver_failure
                         | ~torch.isfinite(decoded.raw_action).all(-1) | ~torch.isfinite(self._elapsed))
            counts = torch.nan_to_num(self._elapsed / float(env.model.opt.timestep), nan=0., posinf=0., neginf=0.)
            substeps = counts.round().long().clamp_min(0)
            full = torch.isclose(self._elapsed, torch.full_like(self._elapsed, CONTROL_DT), rtol=0, atol=2e-5)
            valid = full & ~numerical & ~contact.overflow
            task_failure = transition.failure & ~numerical & ~contact.overflow & ~decoded.command_infeasible & full
            penetration = torch.stack((contact.object_penetration, contact.self_penetration, contact.cross_penetration), -1)
            # Known drop and tracking failures are computed directly by the
            # task adapter. The learned head contributes contact-derived stops.
            contact_failure = valid & contact_termination_mask(
                contact, env.config.termination, progress=transition.progress,
            )
            truncated = transition.truncated & full
            action = decoded.raw_action
            # The command that reached the solver (a delayed finger command differs from the issued one).
            issued = self._codec.encode(decoded.issued if env.sent_command is None else env.sent_command)
            applied = self._codec.encode(self._applied)
            self._auto_reset = transition.done
            self._episode += self._auto_reset
            self._observation = step.observation
            self.common_step_counter += 1
            fraction = contact.fraction.flatten(1)
            self.transition = dict(
                x1=StateCodec.encode(step.state), u=applied, c=issued,
                contact=(fraction > 0).to(action.dtype),
                # Shared Engine keeps 64 historical "torque" channels. The
                # measured qfrc_actuator is 40D; floating wrist DOFs have no actuators.
                torque=torch.nn.functional.pad(self._actuator_force, (0, 24)),
                nan=numerical, valid=valid, full_step=full, physical_executed=substeps > 0,
                safety_failure=contact_failure, drop=step.dropped, depth=contact.object_penetration,
                replay_fields=dict(
                    episode_id=episode, behavior_id=self.behavior_id.clone(),
                    reference_cursor=cursor, next_reference_cursor=transition.progress.cursor,
                    bounded_action=decoded.bounded_action, requested=self._codec.encode(decoded.requested),
                    contact_fraction=fraction, peak_normal_force=contact.peak_normal_force.flatten(1),
                    penetration_m=penetration,
                    physical_substeps=substeps, numerical_failure=numerical, solver_overflow=contact.overflow,
                    command_infeasible=decoded.command_infeasible, task_failure=task_failure,
                    hand_object_penetration_failure=task_failure & hand_object_penetration_failure(
                        contact, env.config.termination, progress=transition.progress),
                    dropped=step.dropped, reference_end=transition.reference_end & full, truncated=truncated,
                    partial_interval=~full, object_tracking_reward=step.reward.object_tracking,
                    hand_tracking_reward=step.reward.hand_tracking, action_regularization=step.reward.regularization,
                ),
            )
            self.transition["replay_fields"].update(
                {f"regularizer_{key}": value for key, value in step.reward.regularizers.items()}
            )
        return {"policy": self._observation}, step.reward.total, transition.terminated | ~full, truncated, {
            "terminal_observation": step.terminal_observation,
        }


def split_boundaries(num_envs, development_fraction, qualification_fraction):
    if not 0 < development_fraction < 1 or not 0 < qualification_fraction < 1:
        raise ValueError("Development and qualification need positive lane fractions")
    development = max(1, int(development_fraction * num_envs))
    qualification = max(1, int(qualification_fraction * num_envs))
    train_end = num_envs - development - qualification
    if train_end < 1:
        raise ValueError("At least one lane per split is required")
    return train_end, train_end + development


class CubeReplay(CausalReplayBuffer):
    """Episode-coherent windows in disjoint persistent lanes plus protected early data."""

    def __init__(self, capacity, physics, *, development_fraction=.1, qualification_fraction=.1,
                 reserve_steps=0, storage_device=None):
        train_end, development_end = split_boundaries(
            physics.num_envs, development_fraction, qualification_fraction)
        if not 0 <= reserve_steps < capacity:
            raise ValueError("Replay capacity must exceed its protected prefix")
        super().__init__(capacity, physics.num_envs, physics.device, 1, train_end,
                         train_root_ids=(0,), holdout_root_ids=(1, 2), storage_device=storage_device)
        self.physics = physics
        self.development_end = development_end
        self.development_fraction = development_fraction
        self.qualification_fraction = qualification_fraction
        self.reserve_steps = reserve_steps
        self.ticks = torch.full((capacity,), -1, dtype=torch.long, device=self.storage_device)
        self.steps_added = 0
        self.generation = 0
        self.training_reference_ranges = None
        lane = torch.arange(physics.num_envs, device=self.device)
        self.split_id = (lane >= train_end).long() + (lane >= development_end).long()

    def add(self, transition):
        measured = self.physics.transition
        for name in ("u", "c"):
            if transition[name] is not measured[name] and not torch.equal(transition[name], measured[name]):
                raise ValueError(f"Replay {name} must match the physical command")
        record = {**transition, **measured["replay_fields"]}
        episode = record["episode_id"]
        generation = torch.full_like(episode, self.generation)
        super().add({
            **record, "physical_episode_id": episode, "source_id": self.split_id,
            "partition_id": self.split_id, "source_train": self.split_id == 0,
            "generation_id": generation, "physical_generation_id": generation,
        })
        self.ticks[(self.ptr - 1) % self.capacity] = self.steps_added
        self.steps_added += 1
        if self.ptr == 0:
            self.ptr = self.reserve_steps

    def chronological(self):
        if self.size < self.capacity:
            return torch.arange(self.size, device=self.storage_device)
        return torch.cat((
            torch.arange(self.reserve_steps, device=self.storage_device),
            torch.arange(self.ptr, self.capacity, device=self.storage_device),
            torch.arange(self.reserve_steps, self.ptr, device=self.storage_device),
        ))

    def _starts(self, window, holdout, imagination=False):
        pool = super()._starts(window, bool(holdout), imagination)
        key = (window, "cube", holdout, imagination)
        if key not in self.pools:
            time, lane = pool.unbind(-1)
            ordered = self.ticks[self.chronological()]
            contiguous = ordered[time + window - 1] - ordered[time] == window - 1
            if holdout:
                pooled_split = lane >= self.development_end
                contiguous &= pooled_split == (holdout == "qualification")
            elif self.training_reference_ranges is not None:
                first = self.data["reference_cursor"][self.chronological()[time], lane]
                last = self.data["reference_cursor"][self.chronological()[time + window - 1], lane]
                inside = torch.zeros_like(contiguous)
                for begin, end in self.training_reference_ranges:
                    inside |= (first >= begin) & (last + 1 < end)
                contiguous &= inside
            selected = pool[contiguous]
            if not len(selected):
                raise ValueError("No complete Cube1 replay windows in this split")
            self.pools[key] = selected
        return self.pools[key]

    def restrict_training_reference_ranges(self, ranges):
        """Keep subsequent fitting outside development and qualification reference intervals."""
        ranges = tuple((int(lo), int(hi)) for lo, hi in ranges)
        if not ranges or any(lo < 0 or hi <= lo for lo, hi in ranges):
            raise ValueError("Need nonempty valid reference ranges for model fitting")
        self.training_reference_ranges = ranges
        self.pools.clear()

    def _failure_membership(self, starts, horizon):
        rows = self.chronological()
        start, lanes = starts.unbind(-1)
        first = rows[start]
        active = torch.ones_like(start, dtype=torch.bool)
        member = torch.zeros_like(active)
        for h in range(min(horizon, self.size)):
            index = start + h
            current = rows[index.clamp_max(self.size - 1)]
            active &= (index < self.size) & (self.ticks[current] - self.ticks[first] == h)
            active &= self.data["valid"][current, lanes]
            active &= self.data["episode_id"][current, lanes] == self.data["episode_id"][first, lanes]
            active &= self.data["generation_id"][current, lanes] == self.data["generation_id"][first, lanes]
            member |= active & self.data["safety_failure"][current, lanes]
            active &= ~self.data["done"][current, lanes]
        return member

    def sample(self, batch, window=1, holdout=False, generator=None, failure_frac=0., failure_horizon=16,
               *, split=None):
        if split is not None:
            if split not in {"train", "development", "qualification"} or holdout:
                raise ValueError("Choose exactly one replay split")
            holdout = False if split == "train" else split
        if holdout and failure_frac:
            raise ValueError("Evaluation splits use unbiased physical windows")
        result = super().sample(batch, window, holdout, generator, failure_frac, failure_horizon)
        result["episode_id"] = result.pop("physical_episode_id")
        result["generation_id"] = result.pop("physical_generation_id")
        return result

    def sample_starts(self, batch, generator=None):
        result = super().sample_starts(batch, generator)
        result["episode_id"] = result.pop("physical_episode_id")
        result["generation_id"] = result.pop("physical_generation_id")
        return result

    def save(self, path, *, identity):
        """Save the selected data locally for reward-only iterations, separate from model checkpoints."""
        path = Path(path)
        if not self.size or not identity:
            raise ValueError("A replay export requires physical samples and an experiment identity")
        rows = self.chronological()
        tmp = path.with_suffix(".partial")
        torch.save(dict(schema=1, identity=identity, capacity=self.capacity, reserve_steps=self.reserve_steps,
                        development_fraction=self.development_fraction, qualification_fraction=self.qualification_fraction,
                        steps_added=self.steps_added, ticks=self.ticks[rows].cpu(),
                        generation=self.generation, data={k: v[rows].cpu() for k, v in self.data.items()}), tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, physics, *, identity, storage_device=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["schema"] != 1 or payload["identity"] != identity:
            raise ValueError("Replay cannot be reused across physical experiment identities")
        result = cls(payload["capacity"], physics, development_fraction=payload["development_fraction"],
                     qualification_fraction=payload["qualification_fraction"], reserve_steps=payload["reserve_steps"],
                     storage_device=storage_device)
        size = len(payload["ticks"])
        if (not 0 < size <= result.capacity or not bool((payload["ticks"].diff() > 0).all())
                or payload["ticks"][-1] >= payload["steps_added"]):
            raise ValueError("Invalid replay chronology")
        for name, values in payload["data"].items():
            if values.shape[:2] != (size, result.num_envs):
                raise ValueError(f"Incorrect saved shape for {name}")
            result.data[name] = torch.empty((result.capacity, *values.shape[1:]),
                                            dtype=values.dtype, device=result.storage_device)
            result.data[name][:size].copy_(values)
        if not torch.equal(result.data["source_id"][0].to(result.device), result.split_id):
            raise ValueError("Replay lane split differs from the current run")
        result.ticks[:size].copy_(payload["ticks"])
        result.size = size
        result.ptr = size if size < result.capacity else result.reserve_steps
        result.wrapped = payload["steps_added"] > result.capacity
        result.steps_added = payload["steps_added"]
        result.generation = payload["generation"] + 1
        return result
