"""V1-D task math and physical context for shared SuperMimic imagination."""

from copy import deepcopy
from dataclasses import dataclass, replace

import torch
from torch import nn

from ..assets.object_assets import graph_object
from ..extremes import largest
from ..mdp import (
    ACTION_DIM, DOMAIN_FACTORS, FINGER_STOP, OBSERVATION_DIM, TEACHER_OBS, WRIST_OBS, WRIST_OLDER_ACTIONS, ActionHistory, Command, GradedPenetrationProgress,
    GradedPenetrationTerminationConfig, V1GRewardConfig, RewardBreakdown,
    TaskProgress, TrackingGoal, Transition, advance, commit_history, decode_action,
    finger_stop, held, next_goal_index, object_errors, observation, reward, trajectory_twist,
)
from ..ppo_train import PPOConfig, make_models, to_observation
from .codec import COMMAND_DIM, DELTA_DIM, STATE_DIM, CommandCodec, StateCodec
from .geometry import CollisionClearance, HandObjectGeometry
from .compound_depth import CompoundDepth, depth_query_model


PROGRESS_KEYS = ("cursor", "steps", "position_failure_steps", "rotation_failure_steps")
PENETRATION_PROGRESS_KEY = "hand_object_penetration_steps"
PERCEPTION_KEY = "perception"
HISTORY_KEYS = (
    "previous_finger_q", "previous_wrist_pose", "previous_wrist_twist",
    "previous_action", "previous_previous_action",
)
MEMORY_WIDTHS = (1, 1, 1, 1, 40, 14, 12, 52, 52)
if WRIST_OBS:  # the wrist-frame observation shows the last five actions
    HISTORY_KEYS += ("older_actions",)
    MEMORY_WIDTHS += (WRIST_OLDER_ACTIONS * ACTION_DIM,)
MEMORY_DIM = sum(MEMORY_WIDTHS)
GRADED_MEMORY_DIM = MEMORY_DIM + 1
WRIST_CONTEXT_DIM = 24
SIM_CONTEXT_DIM = 10
DELTA_GROUPS = (
    ("finger_position", 40, .002),
    ("finger_velocity", 40, .05),
    ("wrist_position", 6, .001),
    ("wrist_rotation", 6, .01),
    ("wrist_linear_velocity", 6, .04),
    ("wrist_angular_velocity", 6, .2),
    ("object_position", 3, .001),
    ("object_rotation", 3, .01),
    ("object_linear_velocity", 3, .04),
    ("object_angular_velocity", 3, .2),
)


def task_memory(progress, history):
    memory = {
        "cursor": progress.cursor,
        "steps": progress.steps,
        "position_failure_steps": progress.position_failure_steps,
        "rotation_failure_steps": progress.rotation_failure_steps,
        "previous_finger_q": history.previous_command.finger_q,
        "previous_wrist_pose": history.previous_command.wrist_pose,
        "previous_wrist_twist": history.previous_wrist_twist,
        "previous_action": history.previous_action,
        "previous_previous_action": history.previous_previous_action,
    }
    if history.older_actions is not None:
        memory["older_actions"] = history.older_actions
    if isinstance(progress, GradedPenetrationProgress):
        memory[PENETRATION_PROGRESS_KEY] = progress.hand_object_penetration_steps
    return memory


def unpack_progress(memory):
    counters = tuple(memory[key] for key in PROGRESS_KEYS)
    if PENETRATION_PROGRESS_KEY in memory:
        return GradedPenetrationProgress(*counters, memory[PENETRATION_PROGRESS_KEY])
    return TaskProgress(*counters)


def unpack_history(memory):
    q, wrist, *rest = (memory[key] for key in HISTORY_KEYS)
    return ActionHistory(Command(q, wrist), *rest)


def pack_memory(memory):
    dtype = memory["previous_finger_q"].dtype
    fields = [memory[key].to(dtype=dtype).unsqueeze(-1) for key in PROGRESS_KEYS]
    fields.extend((memory["previous_finger_q"], memory["previous_wrist_pose"].flatten(-2),
                   memory["previous_wrist_twist"].flatten(-2), memory["previous_action"],
                   memory["previous_previous_action"]))
    if WRIST_OBS:
        fields.append(memory["older_actions"])
    if PENETRATION_PROGRESS_KEY in memory:
        fields.append(memory[PENETRATION_PROGRESS_KEY].to(dtype=dtype).unsqueeze(-1))
    if PERCEPTION_KEY in memory:
        if PENETRATION_PROGRESS_KEY not in memory:
            raise ValueError("The perception running state follows the graded-penetration memory")
        fields.append(memory[PERCEPTION_KEY].to(dtype=dtype))
    return torch.cat(fields, dim=-1)


def decode_memory(encoded):
    cursor, steps, position, rotation, fingers, wrists, twist, *past = (
        encoded[..., :MEMORY_DIM].split(MEMORY_WIDTHS, dim=-1)
    )
    counters = tuple(counter.squeeze(-1).long() for counter in (cursor, steps, position, rotation))
    width = encoded.shape[-1]
    if width >= GRADED_MEMORY_DIM:
        progress = GradedPenetrationProgress(*counters, encoded[..., MEMORY_DIM].long())
    elif width == MEMORY_DIM:
        progress = TaskProgress(*counters)
    else:
        raise ValueError("Unexpected packed Cube1 running-state width")
    history = ActionHistory(Command(fingers, wrists.unflatten(-1, (2, 7))),
                            twist.unflatten(-1, (2, 6)), *past)
    memory = task_memory(progress, history)
    if width > GRADED_MEMORY_DIM:
        from ..perception import PERCEPTION_WIDTH

        if width != GRADED_MEMORY_DIM + PERCEPTION_WIDTH:
            raise ValueError("Unexpected packed Cube1 perception width")
        memory[PERCEPTION_KEY] = encoded[..., GRADED_MEMORY_DIM:]
    return memory


def previous_wrist_context(history):
    """The known start of the wrist servo's next ten-substep trajectory."""
    return CommandCodec.encode(history.previous_command)[..., -WRIST_CONTEXT_DIM:]


def physics_context(env):
    layout, model = env.batch.layout, env.model
    body, geom = layout.object_body_id, layout.object_geom_id
    with env.batch.stream():
        gravity = env.batch.gravity().clone()
    constants = gravity.new_tensor(
        [float(model.body_mass[body]), *model.body_inertia[body], *model.geom_friction[geom]]
        + ([1.] * DOMAIN_FACTORS if TEACHER_OBS else [])
    )
    return torch.cat((gravity, constants.expand(len(gravity), -1)), dim=-1)


def domain_columns(sim):
    """Teacher only: the per-episode randomization factors stored after the ten world-model context columns.

    They are constant within an episode, so imagination carries them unchanged from the replayed start.
    """
    if not TEACHER_OBS:
        return None
    if sim.shape[-1] < SIM_CONTEXT_DIM + DOMAIN_FACTORS:
        raise ValueError("The Teacher context must carry the four randomization factors")
    return sim[..., SIM_CONTEXT_DIM:SIM_CONTEXT_DIM + DOMAIN_FACTORS]


class ExactPPOActor(nn.Module):
    """Deterministic PPO mean and original observation normalization."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, actor_observation):
        if isinstance(actor_observation, torch.Tensor):
            actor_observation = to_observation(actor_observation)
        return self.model(actor_observation)


@dataclass(frozen=True)
class EvaluatedStep:
    scores: RewardBreakdown
    transition: Transition
    history: ActionHistory


class CubeTask:
    """SuperMimic task adapter for the fixed 52D residual policy contract."""

    task_id = "bimanual_hoi_s0_cube1_supermimic_v1e"
    policy_dim = context_dim = OBSERVATION_DIM
    action_dim = ACTION_DIM
    state_dim = STATE_DIM
    command_dim = termination_context_dim = COMMAND_DIM
    contact_dim = 12
    dynamics_dim = STATE_DIM + WRIST_CONTEXT_DIM + SIM_CONTEXT_DIM
    transition_termination = True
    freeze_actor_norm = True
    raw_collection_action = True
    encode_memory = staticmethod(pack_memory)
    decode_memory = staticmethod(decode_memory)

    def __init__(self, physical_env, *, engine_env=None, teacher=None, reward_config=None, replay_factory=None):
        self.physical = physical_env
        self.env = physical_env if engine_env is None else engine_env
        self.device = physical_env.device
        self.reader = self
        self.teacher = teacher
        self.set_reward_config(physical_env.config.reward if reward_config is None else reward_config)
        if getattr(physical_env.reference, "object_asset_id", "cube1") == "cube1":
            geometry = HandObjectGeometry(physical_env.model).to(self.device)
        else:
            geometry = physical_env.hand_object_geometry
        self.codec = StateCodec(geometry)
        self._penetration_geometry = None
        if isinstance(physical_env.config.termination, GradedPenetrationTerminationConfig):
            if geometry.mesh_distance is None:
                self._penetration_geometry = CollisionClearance(physical_env.model).to(self.device)
            else:
                library = graph_object(physical_env.reference.object_asset_id)
                self._penetration_geometry = (
                    CompoundDepth(depth_query_model(physical_env.model), geometry, contacts_per_world=96) if library
                    else CompoundDepth(physical_env.model, geometry)).to(self.device)
        self.commands = CommandCodec()
        self.simulator_context = physics_context(physical_env)
        self.encoder_bias = self.simulator_context.new_empty((physical_env.num_envs, 0))
        self.error_floor = self.simulator_context.new_tensor(
            [scale for _, width, scale in DELTA_GROUPS for _ in range(width)]
        )
        if self.error_floor.numel() != DELTA_DIM:
            raise ValueError("World-model scale must cover all tangent components")
        if replay_factory is not None:
            self.make_replay_buffer = replay_factory

    def set_reward_config(self, config):
        self.physical.config = replace(self.physical.config, reward=config)
        self.reward_config = config

    def make_actor(self):
        if self.teacher is not None:
            return ExactPPOActor(deepcopy(self.teacher))
        obs = self.simulator_context.new_zeros((1, self.policy_dim))
        actor, _ = make_models(obs, PPOConfig())
        return ExactPPOActor(actor)

    def state(self):
        return self.codec.encode(self.physical._state)

    def read(self):
        memory = task_memory(self.physical.progress, self.physical.history)
        if self.physical.perception is not None:
            memory[PERCEPTION_KEY] = self.physical.perception_state
        return self.state(), memory, self.auxiliary(memory)

    def current_goal(self, memory):
        progress = unpack_progress(memory)
        return self.goal(next_goal_index(progress, self.physical.limit(progress.cursor)), held(progress), progress)

    def goal(self, indices, hold=None, progress=None):
        return self.physical._goal(indices, hold, progress)

    @staticmethod
    def auxiliary(memory):
        return previous_wrist_context(unpack_history(memory))

    @staticmethod
    def dynamics(x, simulator_context, auxiliary):
        return torch.cat((x, auxiliary, simulator_context), dim=-1)

    @staticmethod
    def world_model_state_loss(delta, scale):
        normalized = (delta / scale).square()
        parts = normalized.split([width for _, width, _ in DELTA_GROUPS], dim=-1)
        groups = {group[0]: part.mean(-1) for group, part in zip(DELTA_GROUPS, parts, strict=True)}
        return torch.stack(tuple(groups.values()), dim=-1).mean(-1), groups

    def world_model_pose_loss(self, predicted, measured):
        # Both point sets use the same compiled MuJoCo landmark identities.
        points = self.codec.decode(predicted).hand_points
        targets = self.codec.decode(measured).hand_points
        normalized = ((points - targets) / .004).square().sum(-1)
        return .5 * (normalized.mean((-2, -1)) + largest(normalized, (-2, -1)))

    def context(self, x, memory, auxiliary, simulator_context):
        return observation(self.codec.decode(x), self.current_goal(memory), unpack_history(memory),
                           simulator_context[:, :3], domain=domain_columns(simulator_context))

    def policy_observation(self, x, memory, auxiliary):
        # Gravity is fixed within this physical contract.
        return observation(self.codec.decode(x), self.current_goal(memory), unpack_history(memory),
                           self.simulator_context[0, :3], domain=domain_columns(self.simulator_context[0]))

    @staticmethod
    def critic(context):
        return context

    @staticmethod
    def history_from_obs(obs):
        return obs[:, None]

    @staticmethod
    def flatten_history(history):
        return history[:, -1]

    def decode(self, raw, memory, *, goal=None):
        history = unpack_history(memory)
        cfg = self.physical.config
        goal = self.current_goal(memory) if goal is None else goal
        decoded = decode_action(raw, goal, history, self.physical.lower, self.physical.upper, cfg.action,
                                progress=unpack_progress(memory))
        rejected = decoded.command_infeasible
        hold = history.previous_command
        safe = Command(torch.where(rejected[:, None], hold.finger_q, decoded.issued.finger_q),
                       torch.where(rejected[:, None, None], hold.wrist_pose, decoded.issued.wrist_pose))
        return replace(decoded, issued=safe,
                       issued_wrist_twist=torch.where(rejected[:, None, None], 0., decoded.issued_wrist_twist))

    def control_target(self, action, memory, bias):
        command = self.commands.encode(self.decode(action, memory).issued)
        return command, command

    def modeled_depth(self, state, previous=None, previous_command=None, issued=None, records=None):
        geometry = self._penetration_geometry
        if isinstance(geometry, CompoundDepth):
            if previous is None:
                return geometry(state.finger_q, state.wrist_pose, state.object_pose)
            return geometry.interval(previous, state, previous_command, issued, records)
        frames = self.codec.geometry.body_frames(state.finger_q, state.wrist_pose)
        return geometry(*frames, state.object_pose)

    def evaluate_transition(self, x1, memory, decoded, contacts=None, *, state=None, goal=None, previous=None, depth_records=None):
        state = self.codec.decode(x1) if state is None else state
        goal = self.current_goal(memory) if goal is None else goal
        history = unpack_history(memory)
        cfg = self.physical.config
        distance = torch.linalg.vector_norm(state.object_pose[:, None, :3] - state.wrist_pose[..., :3], dim=-1)
        downward = goal.object_pose[:, 2] - state.object_pose[:, 2]
        dropped = (downward > cfg.drop_distance_m) & (distance > cfg.wrist_release_radius_m).all(-1)
        modeled_penetration = None
        penalizes_penetration = (
            isinstance(self.reward_config, V1GRewardConfig) and self.reward_config.penalizes_penetration
        )
        if (contacts is None and isinstance(cfg.termination, GradedPenetrationTerminationConfig)
                and (cfg.termination.terminate_on_penetration or penalizes_penetration)):
            modeled_penetration = largest(self.modeled_depth(
                state, previous, memory["previous_wrist_pose"], decoded.issued.wrist_pose, depth_records))
        progress = unpack_progress(memory)
        limit = self.physical.limit(progress.cursor)
        scores = reward(state, goal, contacts, decoded, history, self.reward_config,
                        termination_config=cfg.termination, modeled_object_penetration=modeled_penetration,
                        contact_guidance=self.physical.contact_guidance(
                            state, next_goal_index(progress, limit), previous=previous,
                            issued_finger=decoded.issued.finger_q),
                        hand_engagement=self.physical.engagement_at(next_goal_index(progress, limit)))
        if FINGER_STOP is not None:
            perception = self.physical.perception if "perception" in memory else None
            zero = None if perception is None else perception.finger_zero(memory["perception"])
            stopped, cost = finger_stop(decoded.issued.finger_q, state.finger_q, None if previous is None else previous.finger_q, zero)
            dropped, scores = dropped | stopped, replace(scores, total=scores.total - cost)
        if self.physical.arm_speed is not None:
            scores = replace(scores, total=scores.total - self.physical.arm_speed(
                decoded.issued_wrist_twist, next_goal_index(progress, limit)))
        if self.physical.loaded_contact is not None:
            perception = self.physical.perception if "perception" in memory else None
            zero = None if perception is None else perception.finger_zero(memory["perception"])
            scores = replace(scores, total=scores.total + self.physical.loaded_contact(
                state, decoded.issued.finger_q, next_goal_index(progress, limit), zero))
        outcome = advance(progress, state, goal, contacts, cfg.horizon,
                          dropped=dropped, raw_action=decoded.raw_action, command_infeasible=decoded.command_infeasible,
                          modeled_object_penetration=modeled_penetration,
                          orientation_relaxation=self.physical.orientation_relaxation,
                          num_states=limit, config=cfg.termination)
        return EvaluatedStep(scores, outcome, commit_history(history, decoded))

    def reward(self, x1, memory, action, issued, contact, torque, soft=False):
        decoded = self.decode(action, memory)
        command = self.commands.decode(issued)
        prior_wrist = memory["previous_wrist_pose"]
        twist = trajectory_twist(prior_wrist, command.wrist_pose)
        decoded = replace(decoded, issued=command,
                          issued_wrist_twist=torch.where(decoded.command_infeasible[:, None, None], 0., twist))
        outcome = self.evaluate_transition(x1, memory, decoded)
        return outcome.scores.total, outcome, outcome.scores

    @staticmethod
    def sample_goal(batch_size):
        return None

    @staticmethod
    def advance_memory(x, memory, action, issued, outcome, next_goal, soft=True):
        return task_memory(outcome.transition.progress, outcome.history)

    @staticmethod
    def imagination_done(outcome):
        return outcome.transition.terminated.to(dtype=outcome.scores.total.dtype)

    def imagination_start_mask(self, memory, reserve):
        return ((memory["cursor"] + reserve < self.physical.limit(memory["cursor"]) - 1)
                & (memory["steps"] + reserve < self.physical.config.horizon))

    @staticmethod
    def replay_auxiliary(auxiliary, issued):
        return issued[..., -WRIST_CONTEXT_DIM:]

    @staticmethod
    def replay_push(x, push, auxiliary):
        # There are no injected disturbances. Replay windows stop before resets.
        return x, auxiliary

    def imagine_push(self, x, memory, auxiliary):
        return x, self.auxiliary(memory)

    @staticmethod
    def torque(x, issued, simulator_context):
        # The legacy reward slot is unused by Cube1; collection stores measured forces.
        return torch.zeros_like(issued)

    def rotation_error(self, x, memory):
        return object_errors(self.codec.decode(x), self.current_goal(memory))[1]
