"""Candidate scheduling, executed-control replay and bounded SuperMimic updates."""

from collections import Counter

import torch

from .....algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from ..v1.learning.adapter import ImaginationAdapter, PhysicalCodec
from ..v1.learning.replay import CausalReplayBuffer
from ..v1.rmb.schema import TICK_NS
from ..v1.task import DT, HISTORY, JOINTS
from ..v1.task.geometry import difference
from ..v1.task.observation import geometry_mask, velocity_mask
from ..v1.task.scale_preflight import fixture_actions
from . import CANDIDATE_TASK_ID


class DirectPhysicalCodec(PhysicalCodec):
    @staticmethod
    def difference(start, end):
        # The engine accumulates deltas as difference(x, pre_reset_x1) and
        # integrates them by addition. The rollout loss only squares this sign.
        return end - start


class ExecutedReplay(CausalReplayBuffer):
    """Attach immutable physical traces before the shared engine resets the lane."""

    def __init__(self, env, capacity, device):
        super().__init__(capacity, env.num_envs, device, HISTORY, env.train_end,
                         train_root_ids=env.catalog.fit_ids, holdout_root_ids=env.catalog.holdout_ids)
        self.env = env

    def add(self, transition):
        physical = self.env.last
        if not torch.equal(transition["c"], physical.c) or not torch.equal(transition["u"], physical.u):
            raise RuntimeError("SuperMimic replay diverged from the actual issued/applied physics command")
        super().add({**transition, "requested": physical.requested, "applied": physical.applied,
                     "ctrl_sequence": physical.ctrl, "torque_sequence": physical.torque,
                     "servo_next": physical.s_next, "physical_substeps": physical.substeps,
                     "physical_event": physical.events, "physical_valid": physical.valid,
                     "contact_depth": physical.contact_depth_m})

    def _starts(self, window, holdout, imagination=False):
        pool = super()._starts(window, holdout, imagination)
        if window == 1:
            return pool
        time, lane = pool.unbind(-1)
        offsets = torch.arange(window, device=self.storage_device)
        rows = self.chronological()[time[:, None] + offsets]
        ticks = self.data["clock_tick"][rows, lane[:, None]]
        complete = self.data["physical_valid"][rows, lane[:, None]].all(-1)
        valid = complete & ticks.diff(dim=-1).eq(TICK_NS).all(-1)
        starts = pool[valid]
        if not len(starts):
            raise ValueError("No complete executed same-clock candidate replay window")
        return starts


class DirectImagination(ImaginationAdapter):
    task_id = CANDIDATE_TASK_ID
    freeze_actor_norm = True

    def __init__(self, env, *, evidence):
        super().__init__(env, smoke=True)
        self.codec = DirectPhysicalCodec()
        self.evidence = evidence
        self.clock_audit = []

    def make_replay_buffer(self, capacity):
        return ExecutedReplay(self.env, capacity, self.device)

    def read(self):
        state, memory, servo = super().read()
        memory["previous_q"] = self.task.predecessor_q
        memory["previous"] = memory["previous"] & self.task.pending.continuous
        memory["earlier_valid"] = memory["earlier_valid"] & self.task.pending.continuous
        return state, memory, servo

    def collection_action(self, action, memory):
        # The existing signed diagnostic pulses exercise all four mechanical
        # blocks without relying on an untrained policy's noise distribution.
        return fixture_actions(action, self.env.common_step_counter)

    def control_target(self, action, memory, bias=None):
        return super().control_target(torch.where(self.task.open_axes, action, 0.), memory, bias)

    def decode_memory(self, encoded):
        memory = super().decode_memory(encoded)
        goal = self.current_goal(memory)
        return {**memory, "alive": goal.permitted, "goal_tick_ns": goal.tick_ns}

    def advance_memory(self, x, memory, action, issued, geometry, next_goal, soft=True):
        # Engine order is command and reward at t, then advance reference to
        # t+20 ms before constructing the next observation and bootstrap.
        previous = self.current_goal(memory)
        action = torch.where(self.task.open_axes, action, 0.)
        new = super().advance_memory(x, memory, action, issued, geometry, next_goal, soft)
        goal = self.current_goal(new)
        consecutive = ((previous.tick_ns == memory["goal_tick_ns"])
                       & (goal.tick_ns - previous.tick_ns == TICK_NS) & (goal.generation == previous.generation))
        self.clock_audit.append(consecutive.detach())
        alive = self.termination(x, memory).eq(0) & goal.permitted & consecutive
        return {**new, "alive": alive, "previous": alive, "goal_tick_ns": goal.tick_ns}

    def termination(self, state, memory):
        terminated = super().termination(state, memory).bool()
        if "alive" in memory:
            terminated = terminated | ~memory["alive"]
        return terminated.to(state.dtype)

    @staticmethod
    def observation_from_history(history, memory):
        return torch.where(memory["alive"][:, None], history.flatten(1), 0.)

    def reward(self, state, memory, action, issued, contact, torque, soft=False):
        goal = self.current_goal(memory)
        geom = self.task.geometry(state[:, :JOINTS])
        velocity = difference(geom, self.task.geometry(memory["q"]), DT)
        allowed = self.termination(state, memory).eq(0)
        requested = goal.nominal + torch.where(self.task.open_axes, action, 0.) * self.task.guard.scale
        projected = ((issued - requested).abs() / self.task.guard.scale).amax(-1)
        # Contact probabilities contribute to soft utility only. The existing
        # independent physical command and sweep checks retain sole authority.
        clearance = self.task.reward.clearance + self.task.reward.margin_band * (1 - contact[:, 10:].amax(-1))
        result = self.task.reward(geom, velocity, geometry_mask(allowed), velocity_mask(allowed), goal,
                                  issued - goal.nominal, memory["residual"], memory["earlier"],
                                  self.task.guard.scale, memory["previous"], memory["earlier_valid"],
                                  projected, clearance, allowed, soft=soft)
        return result.value, geom, result.terms

    def state_dict(self):
        return {**super().state_dict(), "checked_input_evidence": self.evidence}

    def load_state_dict(self, snapshot):
        if snapshot.get("checked_input_evidence") != self.evidence:
            raise ValueError("Smoke checkpoint was written against different candidate windows or runtime")
        super().load_state_dict(snapshot)


class BoundedLearner(SuperMimicEngine):
    """Permit one actual WM, Actor and Critic update in the diagnostic only."""

    planned_updates = frozenset(("wm", "actor", "critic"))

    def __init__(self, task, cfg, output):
        self.update_counts = Counter()
        self.collection_ticks = 0
        self.imagined_transitions = 0
        if cfg.max_iterations != 1 or cfg.critic_epochs != 1 or cfg.critic_minibatches != 1 or cfg.failure_head:
            raise ValueError("Candidate smoke permits one bounded update per network")
        super().__init__(task, cfg, output)

    def learn(self):
        raise RuntimeError("The candidate is a bounded optimizer smoke entry point")

    def collect(self, steps):
        if steps < 1 or self.collection_ticks + steps > self.cfg.warmup_steps:
            raise ValueError("Candidate physical transition budget exceeded")
        self.collection_ticks += steps
        return super().collect(steps)

    def optimize(self, name, loss):
        if name == "fail_head":
            # The smoke has no independent positive/negative failure corpus.
            return
        if name not in self.planned_updates or self.update_counts[name]:
            raise RuntimeError(f"Candidate optimizer update budget exceeded for {name}")
        super().optimize(name, loss)
        norm = self.last_gradients[name]
        step = self.optimizers[name].state
        if not step or not (0 < norm < float("inf")):
            raise RuntimeError(f"{name} produced no finite nonzero optimizer step")
        self.update_counts[name] += 1

    def policy_update(self):
        if self.update_counts != Counter(wm=1):
            raise RuntimeError("Policy smoke requires exactly one prior World Model update")
        self.task.clock_audit.clear()
        result = super().policy_update()
        audit = self.task.clock_audit
        if len(audit) != self.cfg.horizon or not torch.stack(audit).all():
            raise RuntimeError("Imagination used a nonconsecutive clock or crossed a generation")
        self.imagined_transitions = sum(row.numel() for row in audit)
        return result

    def limit_value(self, value):
        return super().limit_value(value).clamp_min(0.)
