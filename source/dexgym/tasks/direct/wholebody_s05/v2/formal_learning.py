"""Batched sampling and SuperMimic adapters for the 2540-channel task."""

from collections import Counter
import math

import torch

from .....algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from ..v1.learning.adapter import ImaginationAdapter, ResidualEnvAdapter
from ..v1.rmb.schema import TICK_NS
from ..v1.task.reward import Reward
from ..v1.task.safety import Stop
from .learning import DirectImagination, DirectPhysicalCodec


TASK_ID = "s05-v1-b54-generalist-compact2540"


class BalancedEnv(ResidualEnvAdapter):
    """Choose a source before a motion start. Keep fit and Train holdout disjoint."""

    def __init__(self, task, catalog, *, seed=49, holdout_envs=64, max_episode=160, static_fraction=0.):
        super().__init__(task, catalog, seed=seed, holdout_envs=holdout_envs, max_episode=max_episode)
        self.curriculum_iteration = 0
        self.sample_count = torch.zeros((len(catalog.root_ids), 2), dtype=torch.int64, device=self.device)
        self.complete_transitions = 0
        self.substeps = 0
        self.events = Counter()
        self.optimizer_steps = Counter()
        self.report_collection = None
        self.static_fraction = static_fraction
        self.static_intervals = 0
        self.tables = {}
        for name, roots, pool in (("fit", catalog.fit_ids, catalog.fit_pool),
                                  ("holdout", catalog.holdout_ids, catalog.holdout_pool)):
            if not roots:
                continue
            for kind in ("any", "quiet", "moving"):
                choices = []
                for root in roots:
                    keeps = catalog.source[pool] == root
                    if kind == "quiet":
                        keeps &= ~catalog.moving[pool]
                    elif kind == "moving":
                        keeps &= catalog.moving[pool]
                    choices.append(pool[keeps])
                # If a motion class is unsupported for a source, keep that source
                # in the unconstrained pool and count its realized sampling class.
                choices = [row if row.numel() else pool[catalog.source[pool] == root]
                           for root, row in zip(roots, choices, strict=True)]
                if any(not row.numel() for row in choices):
                    raise ValueError(f"No qualified RSI starts in a declared {name} source")
                arrays = torch.cat(choices)
                sizes = torch.tensor([len(row) for row in choices], device=self.device)
                self.tables[name, kind] = (arrays, sizes, sizes.cumsum(0) - sizes)

    def _draw(self, count, role, kind):
        candidates, lengths, offsets = self.tables[role, kind]
        source = torch.randint(len(lengths), (count,), generator=self.generator, device=self.device)
        position = torch.rand(count, generator=self.generator, device=self.device)
        offset = (position * lengths[source]).long().minimum(lengths[source] - 1)
        return candidates[offsets[source] + offset]

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        fit = ids[ids < self.train_end]
        held = ids[ids >= self.train_end]
        it = self.curriculum_iteration
        quiet_fraction = .15 if it < 500 else .75 if it < 2000 else .15 if it < 5000 else .40
        if fit.numel():
            quiet = torch.rand(len(fit), generator=self.generator, device=self.device) < quiet_fraction
            self.cursor[fit] = torch.where(quiet, self._draw(len(fit), "fit", "quiet"),
                                           self._draw(len(fit), "fit", "moving"))
            if self.static_fraction:
                proportion = self.static_fraction if it < 2000 else .15 if it < 5000 else .40
                fixed = torch.rand(len(fit), generator=self.generator, device=self.device) < proportion
                self.cursor[fit] = torch.where(fixed, self.catalog.held_cursor(self.cursor[fit]), self.cursor[fit])
        if held.numel():
            self.cursor[held] = self._draw(len(held), "holdout", "any")
        self.episode[ids] += 1
        cursor = self.cursor[ids]
        self.episode_remaining[ids] = self.catalog.intervals_remaining(cursor).clamp_max(self.maximum_episode)
        row, _, _ = self.catalog.decode(cursor)
        home = self.catalog.frames.nominal[row]
        self.task.reset(ids, home, torch.zeros_like(home))
        self.active[ids] = True
        if fit.numel():
            cursor = self.cursor[fit]
            row, fixed, _ = self.catalog.decode(cursor)
            choice = 2 * self.catalog.source[row] + (self.catalog.moving[row] & ~fixed).long()
            self.sample_count.reshape(-1).index_add_(0, choice, torch.ones_like(choice))
        return {"policy": self.task.observe(self.catalog.target(self.cursor))}, {}

    def step(self, action):
        _, fixed, _ = self.catalog.decode(self.cursor)
        result = super().step(action)
        fatal = self.last.events & (Stop.OVERFLOW | Stop.BAD_FEEDBACK | Stop.TIMING | Stop.INVALID_ACTION)
        if fatal.any():
            raise RuntimeError(f"Invalid physical backend, feedback or policy action in {int(fatal.count_nonzero())} lanes")
        self.transition["rollout_stats"]["residual_saturation"] = self.last.action.abs().amax(-1).ge(.98).float()
        self.complete_transitions += int(self.last.valid.sum())
        self.static_intervals += int((fixed & self.last.valid).sum())
        self.substeps += int(self.last.substeps.sum())
        event, count = self.last.events.unique(return_counts=True)
        self.events.update(dict(zip(event.tolist(), count.tolist(), strict=True)))
        if self.report_collection is not None and self.common_step_counter % 5 == 0:
            self.report_collection(self)
        return result

    def state_dict(self):
        return {
            **super().state_dict(), "complete_transitions": self.complete_transitions,
            "substeps": self.substeps, "events": dict(self.events), "sample_count": self.sample_count.cpu(),
            "optimizer_steps": dict(self.optimizer_steps),
            "fixed_target_complete_intervals": self.static_intervals,
        }

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.complete_transitions = state["complete_transitions"]
        self.substeps = state["substeps"]
        self.events = Counter(state["events"])
        self.optimizer_steps.clear()
        self.optimizer_steps.update(state["optimizer_steps"])
        self.static_intervals = state.get("fixed_target_complete_intervals", 0)
        self.sample_count.copy_(state["sample_count"])


class FormalImagination(DirectImagination):
    task_id = TASK_ID
    freeze_actor_norm = False

    def __init__(self, env, *, evidence, gate, joint_continuation=False, legacy_contact_resume=False):
        ImaginationAdapter.__init__(self, env, actor_gate=gate)
        self.codec = DirectPhysicalCodec()
        self.evidence = evidence
        self.joint_continuation = joint_continuation
        self.legacy_contact_resume = legacy_contact_resume

    def control_target(self, action, memory, bias=None):
        if not self.joint_continuation:
            return super().control_target(action, memory, bias)
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite imagined action")
        task = self.task
        goal = self.current_goal(memory)
        with torch.no_grad():
            decision = task.guard.decide(action, goal.nominal, memory["command"], memory["q"],
                                         memory["servo"], memory["alive"] & goal.permitted,
                                         goal.nominal_valid[:, 0], task.open_axes)
        soft, _ = super().control_target(action, memory, bias)
        # Use the actual sampled admission decision in the forward pass and the
        # local projection derivative only on admitted actions.
        issued = decision.issued + torch.where(decision.fallback[:, None], 0., soft - soft.detach())
        memory["sampled_fallback"] = decision.fallback
        memory["sampled_stop"] = decision.hard_stop
        return issued, self.profile.applied_interval(memory["servo"], issued).mean(1)

    def termination(self, state, memory):
        done = super().termination(state, memory)
        if "sampled_stop" in memory:
            return torch.maximum(done, memory["sampled_stop"].to(done.dtype))
        return done

    def collection_action(self, action, memory):
        command = ImaginationAdapter.collection_action(self, action, memory)
        row, fixed, _ = self.catalog.decode(memory["cursor"])
        steady = fixed & row.remainder(4).ne(0) & (self.gate is None or not self.gate(None))
        return torch.where(steady[:, None], 0., command)

    def replay_metadata(self, memory):
        cursor = memory["cursor"]
        row, fixed, _ = self.catalog.decode(cursor)
        target = self.catalog.target(cursor)
        return dict(source_id=self.catalog.source[row],
                    partition_id=torch.where(fixed, target.generation, self.catalog.partition[row]),
                    episode_id=self.env.episode.clone(), generation_id=target.generation,
                    clock_tick=target.tick_ns,
                    source_train=torch.arange(self.env.num_envs, device=self.device) < self.env.train_end)

    def advance_memory(self, x, memory, action, issued, geometry, next_goal, soft=True):
        previous = self.current_goal(memory)
        action = torch.where(self.task.open_axes, action, 0.)
        new = ImaginationAdapter.advance_memory(self, x, memory, action, issued, geometry, next_goal, soft)
        goal = self.current_goal(new)
        consecutive = ((previous.tick_ns == memory["goal_tick_ns"])
                       & (goal.tick_ns - previous.tick_ns == TICK_NS) & (goal.generation == previous.generation))
        alive = self.termination(x, memory).eq(0) & goal.permitted & consecutive
        return {**new, "alive": alive, "previous": alive, "goal_tick_ns": goal.tick_ns}

    def reward(self, state, memory, action, issued, contact, torque, soft=False):
        if self.joint_continuation and soft and not torch.isfinite(state).all():
            raise FloatingPointError("Non-finite imagined physical state")
        value, geometry, terms = super().reward(state, memory, action, issued, contact, torque, soft)
        allowed = self.termination(state, memory).eq(0)
        goal = self.current_goal(memory)
        servo = self.replay_auxiliary(memory["servo"], issued)
        result = self.task.continuability.add(Reward(value, terms, {}), state, issued, servo,
                                             goal.nominal_velocity, allowed)
        value = result.value
        if "sampled_fallback" in memory:
            value = torch.where(memory["sampled_fallback"], 0., value)
        return value, geometry, {**result.terms, **result.penalties}

    def state_dict(self):
        return {**super().state_dict(), "catalog_and_model_evidence": self.evidence}

    def load_state_dict(self, state):
        saved = state.get("catalog_and_model_evidence")
        if self.legacy_contact_resume:
            # The caller pins the only legacy checkpoint eligible for this
            # migration. All other catalog, model and Servo evidence stays fixed.
            previous = {k: v for k, v in self.evidence.items() if k != "max_penetration_mm"}
            previous["geometry_library"] = "aa9845ee12a7f0fd5ccbfe241632b712dd56b135a69f5f941b713879e3506bc0"
            if saved != previous or state.get("checked_input_evidence") != previous:
                raise ValueError("Signed 1101 checkpoint source evidence differs")
            state = {**state, "catalog_and_model_evidence": self.evidence,
                     "checked_input_evidence": self.evidence}
        elif saved != self.evidence:
            raise ValueError("Checkpoint model, task or packed reference data differ")
        DirectImagination.load_state_dict(self, state)


class FormalEngine(SuperMimicEngine):
    """Retain shared training math and account for successful optimizer steps."""

    def __init__(self, task, cfg, run, *, velocity_weight=1.):
        self.optimizer_steps = task.env.optimizer_steps
        self.velocity_weight = velocity_weight
        super().__init__(task, cfg, run)

    def collect(self, steps):
        self.env.curriculum_iteration = self.iteration
        result = super().collect(steps)
        return {**result, "actual_mujoco_substeps": self.env.substeps,
                "complete_intervals": self.env.complete_transitions,
                "fixed_target_complete_intervals": self.env.static_intervals,
                "gpu_replay_bytes": self.buffer.allocated_bytes,
                **{"updates_" + name: self.optimizer_steps[name] for name in ("wm", "actor", "critic")}}

    def step_gradients(self, name, optimizers):
        super().step_gradients(name, optimizers)
        if not math.isfinite(self.last_gradients[name]):
            raise FloatingPointError(f"Non-finite {name} gradient")
        if self.last_gradients[name] > 0:
            self.optimizer_steps[name] += 1

    def optimize(self, name, loss):
        if name != "fail_head" or self.cfg.failure_head:
            super().optimize(name, loss)

    def fit_world_model(self, holdout=False):
        self.task.wm_error_scale = None
        if not holdout and self.velocity_weight != 1.:
            scale = torch.maximum(self.wm.delta_norm.std(), self.wm.error_floor).clone()
            scale[54:] /= math.sqrt(self.velocity_weight)
            self.task.wm_error_scale = scale
        return super().fit_world_model(holdout)

    def limit_value(self, value):
        return super().limit_value(value).clamp_min(0.)
