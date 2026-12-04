"""Register and apply a scalar reward revision at an evaluated Cube1 checkpoint."""

from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path

from ..mdp import RewardConfig


_SCALE_FIELDS = frozenset({
    "position_m", "rotation_rad", "linear_velocity_m_s", "angular_velocity_rad_s",
    "finger_rad", "keypoint_m", "wrist_position_m", "wrist_rotation_rad",
    "relative_position_m", "relative_rotation_rad",
})
_PENALTY_FIELDS = frozenset({
    "action_rate_weight", "action_acceleration_weight", "wrist_residual_weight", "boundary_weight",
})
_RATIONALE_FIELDS = (
    "observed_problem", "hypothesis", "expected_effect", "primary_metric",
    "acceptable_regression", "rollback_condition",
)


@dataclass(frozen=True)
class RewardRevision:
    previous: RewardConfig
    reward: RewardConfig
    audit: dict


def _json_evidence(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data, sha256(raw).hexdigest()


def prepare_reward_revision(engine, proposal, checkpoint, *, formal_iterations):
    """Validate and bind an explicit proposal before touching training state.

    The caller has restored the source checkpoint and records the returned
    audit before applying it. An ordinary milestone can retain its task.
    """
    iteration = engine.iteration
    version = engine.task_version
    if not isinstance(proposal, dict):
        raise ValueError("Expected a JSON object for the reward proposal")
    if iteration < 5000 or iteration not in formal_iterations or iteration >= engine.cfg.max_iterations:
        raise ValueError("A reward change requires a completed formal milestone with training remaining")
    if proposal.get("iteration") != iteration or proposal.get("from_version") != version:
        raise ValueError("Reward proposal must identify the restored training iteration and task version")
    next_version = proposal.get("version")
    if not isinstance(next_version, str) or not next_version.strip() or next_version == version:
        raise ValueError("Reward proposal requires a distinct task version")
    rationale = {name: proposal.get(name) for name in _RATIONALE_FIELDS}
    if any(not isinstance(value, str) or not value.strip() for value in rationale.values()):
        raise ValueError("Reward proposal requires an observed problem, hypothesis, expected effect, "
                         "primary metric, acceptable regression and rollback condition")

    patch = proposal.get("reward_patch")
    if not isinstance(patch, dict) or len(patch) != 1:
        raise ValueError("Reward proposal must specify exactly one scalar change")
    name, value = next(iter(patch.items()))
    if name not in _SCALE_FIELDS | _PENALTY_FIELDS:
        raise ValueError(f"Unsupported scalar reward field: {name}")
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (name in _SCALE_FIELDS and value == 0):
        raise ValueError("Reward scales must be finite and positive, and penalties must be finite and nonnegative")
    previous = engine.task.reward_config
    if previous != engine.task.physical.config.reward:
        raise ValueError("Physical and imagined rewards differ before the proposed change")
    if float(value) == getattr(previous, name):
        raise ValueError("Reward proposal must change the field's current value")
    updated = replace(previous, **{name: float(value)})

    checkpoint = Path(checkpoint).resolve()
    expected_checkpoint = f"checkpoint_{iteration:05d}.pt"
    if checkpoint.name != expected_checkpoint:
        raise ValueError("Reward proposal must originate at a formal evaluation checkpoint")
    folder = checkpoint.parent / "evaluations" / f"{iteration:05d}"
    marker, marker_hash = _json_evidence(folder / "completed.json")
    if (marker.get("iteration") != iteration or marker.get("checkpoint") != expected_checkpoint
            or marker.get("task_version") != version):
        raise ValueError("Formal evaluation marker does not match the restored checkpoint")
    evaluation, evaluation_hash = _json_evidence(folder / "evaluation.json")
    full = evaluation.get("full")
    if (evaluation.get("backend") != "Native MuJoCo" or evaluation.get("gravity_g") != 1.
            or evaluation.get("reference_sha256") != engine.task.physical.reference.sha256
            or not isinstance(full, dict) or full.get("planned_control_intervals") != 640
            or full.get("start_frame") != 0):
        raise ValueError("Evaluated reward change requires the frozen full-reference Native MuJoCo evaluation")

    with checkpoint.open("rb") as source:
        checkpoint_hash = file_digest(source, "sha256").hexdigest()
    if proposal.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Reward proposal checkpoint SHA-256 does not match the evaluation source")
    claimed_hash = marker.get("checkpoint_sha256")
    if claimed_hash is not None and claimed_hash != checkpoint_hash:
        raise ValueError("Formal evaluation marker refers to different checkpoint contents")

    audit = dict(
        schema=1, decision="CHANGE_REWARD", iteration=iteration, first_iteration=iteration + 1,
        from_version=version, version=next_version, **rationale,
        reward_change={"field": name, "before": getattr(previous, name), "after": float(value)},
        previous_reward_config=asdict(previous), reward_config=asdict(updated),
        checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
        evaluation_marker_sha256=marker_hash, native_evaluation_sha256=evaluation_hash,
        native_full_observed_controls=full.get("observed_control_intervals"),
        native_full_complete=full.get("complete"),
        replay_control_ticks_before_change=engine.buffer.steps_added,
        policy_updates_before_change=engine.policy_updates,
        critic_calibration_policy_updates=engine.critic_calibration_steps,
        replay_reward_usage="historical rollout diagnostic only",
        real_critic_rebase="clear prior reward segments and collect with the active reward",
        critic_parameters="retained and recalibrated",
        fixed_comparison_reward="Task-R0 on independent Native MuJoCo physical replays",
    )
    return RewardRevision(previous, updated, audit)


def apply_reward_revision(engine, revision):
    """Keep the current physical state, model, replay and optimizers on the new objective."""
    audit = revision.audit
    if (engine.iteration != audit["iteration"] or engine.task_version != audit["from_version"]
            or engine.task.reward_config != revision.previous
            or engine.task.physical.config.reward != revision.previous
            or engine.policy_updates != audit["policy_updates_before_change"]
            or engine.buffer.steps_added != audit["replay_control_ticks_before_change"]):
        raise ValueError("Apply a reward revision at the exact audited control boundary")
    engine.task.set_reward_config(revision.reward)
    engine.task_version = audit["version"]
    engine.real_critic_batch = None
    engine.reward_calibration_start_policy_update = engine.policy_updates
    if engine.actor_gradient_graph is not None:
        engine.actor_gradient_graph.reset()


def critic_recalibration_fraction(engine):
    """Ramp the post-revision value bootstrap from zero on the active reward."""
    start = getattr(engine, "reward_calibration_start_policy_update", None)
    if start is None:
        return 1.
    return min(1., max(0., (engine.policy_updates - start) / max(1, engine.critic_calibration_steps)))
