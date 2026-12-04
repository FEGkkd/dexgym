"""Keep short-horizon readiness separate from formal model qualification."""

from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from ...mdp import ACTION_DIM, CONTROL_DT, commit_history
from ..codec import DELTA_SLICES, STATE_SLICES
from ..contact_qualification import PROTOCOL as FORMAL_CONTACT_PROTOCOL, _anchor_rows
from ..qualification import (
    OBJECT_RESPONSE_FLOORS, PREDICTION_LIMITS, _error_report, _prediction_errors, _response_metrics,
    _response_significant, _world_rotation_tangent, constant_velocity,
)
from ..task_adapter import task_memory, unpack_history, unpack_progress
from ..train import module_hash


SCHEMA = "dexgym.v1e2.readiness.v1"
SHORT_HORIZONS = (1, 2)
LEVEL1 = {
    "1": {"object_position_mm": 5., "object_rotation_deg": 8., "keypoint_mm": 6.},
    "2": {"object_position_mm": 8., "object_rotation_deg": 12., "keypoint_mm": 8.},
}
PILOT = {
    "direction_agreement": .60,
    "cosine_median": .30,
    "min_response_episodes_per_object_channel": 12,
    "min_forecast_episodes": 24,
    "min_usefulness_episodes": 24,
    "min_viable_actor_source_episodes": 24,
    "gain_median_strictly_above": 0.,
    "ascent_vs_random_fraction_strictly_above": .50,
    "limits_any_case": {"object_position_mm": 100., "object_rotation_deg": 90., "keypoint_mm": 50.},
    "unloaded_hand_predicted_wrench": {"force_n": 8., "moment_nm": .08, "maximum_case_fraction": .05},
    "repeat_noise_policy": "Use matched physical repeat-center return difference as a per-case win margin.",
}


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(_canonical(value)).hexdigest()


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(letter in "0123456789abcdef" for letter in value)


def freeze_protocol(path, *, development_binding):
    """Bind the user's candidates to an audited development set before qualification."""
    if (development_binding.get("split") != "development"
            or not all(_hash(development_binding.get(key)) for key in ("reference_sha256", "development_data_sha256"))):
        raise ValueError("Readiness preregistration requires the physical development split and its digest")
    protocol = dict(schema=SCHEMA, development_binding=development_binding, level1_forecast=LEVEL1,
                    level1=PILOT, level2_forecast={str(h): limits for h, limits in PREDICTION_LIMITS.items()},
                    level2_contact=FORMAL_CONTACT_PROTOCOL,
                    level2_usefulness=dict(min_cases=24, min_win_fraction=.55, strict_positive_median=True))
    # Round-trip tuples as JSON lists so a loaded receipt compares exactly.
    frozen = json.loads(_canonical(protocol))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(frozen, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("A different readiness protocol is already frozen") from None
    return frozen


def _actor_pulse(engine, state, memory, sim, auxiliary, raw_tape, direction):
    task = engine.task
    zeros = direction.new_zeros(len(direction))

    def imagine(amount):
        x, m, aux = state, memory, auxiliary
        result = []
        for tick in range(raw_tape.shape[1]):
            action = raw_tape[:, tick] + amount[:, None] * direction if tick == 0 else raw_tape[:, tick]
            decoded = task.decode(action, m)
            issued = task.commands.encode(decoded.issued)
            x, _ = engine.wm(x, issued, task.dynamics(x, sim, aux))
            progress = unpack_progress(m)
            progress = replace(progress, cursor=progress.cursor + 1, steps=progress.steps + 1)
            m = task_memory(progress, commit_history(unpack_history(m), decoded))
            aux = task.replay_auxiliary(aux, issued)
            result.append(x)
        return torch.stack(result)

    x, derivative = torch.func.jvp(imagine, (zeros,), (torch.ones_like(zeros),))
    sl = STATE_SLICES["object_rotation"]
    return dict(object_position=derivative[..., STATE_SLICES["object_position"]],
                object_rotation=_world_rotation_tangent(x[..., sl].unflatten(-1, (3, 3)),
                                                        derivative[..., sl].unflatten(-1, (3, 3))))


def _canonical_groups(data):
    direction = data["direction_id"]
    single = (direction >= 0) & (direction < ACTION_DIM)
    left = (direction < 20) | ((direction >= 40) & (direction < 43)) | ((direction >= 46) & (direction < 49))
    return dict(all=torch.ones_like(left), left=single & left, right=single & ~left, coupled=~single)


@torch.no_grad()
def measure_short_horizons(engine, data, *, evidence_role="qualification", batch_size=128):
    """Evaluate H1 and H2 from disjoint real snapshot branches and fixed issued tapes."""
    if evidence_role not in ("development", "qualification") or data.get("split") != evidence_role:
        raise ValueError("Short-horizon readiness requires an explicitly held-out real split")
    if (not 1 <= batch_size <= 512 or len(data["start"]) < 1 or data["state"].shape[1] < 2
            or data["state"].shape[2] != 4 or data["raw"].shape[2] != 4):
        raise ValueError("Require two or more controls with center, repeat, plus and minus physical branches")
    task = engine.task
    anchors = _anchor_rows(data)
    initial = current = data["start"][anchors, 0]
    aux = data["auxiliary"][anchors, 0]
    sim = task.simulator_context[:1].expand(len(anchors), -1)
    source_hands = (data["initial_contact"][anchors] > 0).any(-1)
    prediction = {}
    invalid_wrench = torch.zeros(len(anchors), dtype=torch.bool, device=anchors.device)
    large_unloaded = torch.zeros_like(invalid_wrench)
    for h in SHORT_HORIZONS:
        tick = h - 1
        command = data["issued"][anchors, tick, 0]
        dynamics = task.dynamics(current, sim, aux)
        wrench_output = getattr(engine.wm, "forward_with_aux", None)
        if wrench_output is None:
            current, _ = engine.wm(current, command, dynamics)
        else:
            current, _, output = wrench_output(current, command, dynamics)
            wrench = output["wrench"]
            measured_hands = (data["contact"][anchors, tick, 0].reshape(-1, 2, 6) > 0).any(-1)
            false_large = ((wrench[..., :3].norm(dim=-1) > PILOT["unloaded_hand_predicted_wrench"]["force_n"])
                           | (wrench[..., 3:].norm(dim=-1) > PILOT["unloaded_hand_predicted_wrench"]["moment_nm"]))
            large_unloaded |= (false_large.any(1) & ~measured_hands).any(-1)
            invalid_wrench |= ~torch.isfinite(wrench).flatten(1).all(-1)
        aux = task.replay_auxiliary(aux, command)
        expected = data["state"][anchors, tick, 0]
        observed = data["center_valid"][anchors, tick] & data["solver_match"][anchors, 0]
        truth = task.codec.decode(expected)
        alternatives = {"world_model": current, "persistence": initial,
                        "constant_velocity": constant_velocity(task.codec, initial, h * CONTROL_DT)}
        masks = dict(all=observed, left_only=observed & source_hands[:, 0] & ~source_hands[:, 1],
                     right_only=observed & ~source_hands[:, 0] & source_hands[:, 1],
                     both=observed & source_hands.all(-1), no_contact=observed & ~source_hands.any(-1))
        reports = {}
        for label, model in alternatives.items():
            errors = _prediction_errors(task.codec, model, expected, truth)
            reports[label] = {mode: _error_report(errors, include) for mode, include in masks.items()}
        model_errors = _prediction_errors(task.codec, current, expected, truth)
        diverged = torch.zeros_like(observed)
        for name, limit in PILOT["limits_any_case"].items():
            diverged |= ~torch.isfinite(model_errors[name]) | (model_errors[name] > limit)
        diverged |= ~torch.isfinite(current).all(-1)
        prediction[str(h)] = dict(predictors=reports, denominators={key: int(value.sum()) for key, value in masks.items()},
                                  observed_episodes=int(data["episode"][anchors][observed].unique().numel()),
                                  divergence_cases=int((diverged & observed).sum()),
                                  explicit_wrench_output=wrench_output is not None,
                                  nonfinite_wrench_cases=int((observed & invalid_wrench).sum()),
                                  large_unloaded_hand_wrench_cases=int((observed & large_unloaded).sum()))

    device = data["raw"].device
    grad_chunks, parity_chunks = {}, []
    for rows in torch.arange(len(data["raw"]), device=device).split(batch_size):
        m = {key: value[rows] for key, value in data["memory"].items()}
        raw = data["raw"][rows, :max(SHORT_HORIZONS), 0]
        issued = task.commands.encode(task.decode(raw[:, 0], m).issued)
        parity_chunks.append((issued - data["issued"][rows, 0, 0]).abs().amax(-1))
        grads = _actor_pulse(engine, data["start"][rows, 0], m, task.simulator_context[:1].expand(len(rows), -1),
                             data["auxiliary"][rows, 0], raw, data["directions"][rows])
        for channel, values in grads.items():
            grad_chunks.setdefault(channel, []).append(values)
    derivatives = {channel: torch.cat(values, 1) for channel, values in grad_chunks.items()}
    error = torch.cat(parity_chunks)
    parity = torch.isfinite(error) & (error <= FORMAL_CONTACT_PROTOCOL["issued_center_max_abs_error"])
    groups = _canonical_groups(data)
    gradient = {}
    eps = data["epsilon"][:, None]
    for h in SHORT_HORIZONS:
        tick = h - 1
        sample = data["state"][:, tick]
        truth = task.codec.difference(sample[:, 3], sample[:, 2]) / (2 * eps)
        noise = task.codec.difference(sample[:, 0], sample[:, 1])
        accepted = (data["valid"][:, tick] & data["stable_controller"][:, tick] & data["stable_contact"][:, tick]
                    & data["temporal_stable_contact"][:, tick] & data["action_excited"] & parity
                    & data["solver_match"].all(-1))
        reports = {}
        for label, selected in groups.items():
            reports[label] = {}
            for channel, floor in OBJECT_RESPONSE_FLOORS.items():
                use, sl = accepted & selected, DELTA_SLICES[channel]
                predicted = derivatives[channel][tick]
                result = _response_metrics(predicted, truth[:, sl], noise[:, sl], use, floor, eps)
                useful = use & _response_significant(eps * truth[:, sl], noise[:, sl], floor)
                useful &= torch.isfinite(predicted).all(-1)
                result["compared_distinct_episodes"] = int(data["episode"][useful].unique().numel())
                reports[label][channel] = result
        gradient[str(h)] = dict(groups=reports, eligible=int(accepted.sum()),
                                eligible_distinct_episodes=int(data["episode"][accepted].unique().numel()))
    identity = dict(split=evidence_role, model_sha256=module_hash(engine.wm), actor_sha256=module_hash(engine.actor))
    return (dict(**identity, horizons=prediction), dict(**identity, horizons=gradient,
            command_parity=dict(matched=int(parity.sum()), total=len(parity))))


def _match(report, binding):
    return (isinstance(report, dict) and report.get("split") == "qualification"
            and report.get("model_sha256", report.get("evaluated_wm_sha256")) == binding["model_sha256"]
            and report.get("actor_sha256", report.get("evaluated_actor_sha256")) == binding["actor_sha256"])


def _at(value, limit, compare):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and compare(value, limit)


def _forecast(report, h, limits):
    measured = report.get("horizons", {}).get(str(h), {})
    observed = measured.get("predictors", {}).get("world_model", {}).get("all", {})
    return all(observed.get(name, {}).get("nonfinite") == 0 and _at(
        observed.get(name, {}).get("p95"), limit, lambda value, maximum: value <= maximum)
        for name, limit in limits.items())


def _pilot_usefulness(evidence, binding, h):
    if (not isinstance(evidence, dict) or evidence.get("protocol") != "matched_open_loop_one_pulse_contact_e2"
            or evidence.get("horizon_control_intervals") != h or evidence.get("split") != "qualification"
            or evidence.get("reference_sha256") != binding["reference_sha256"]
            or evidence.get("evaluated_wm_sha256") != binding["model_sha256"]
            or evidence.get("evaluated_actor_sha256") != binding["actor_sha256"]
            or evidence.get("source_actor_sha256") != binding["actor_sha256"]
            or evidence.get("current_policy_source_only") is not True
            or not _hash(evidence.get("usefulness_registration_sha256"))):
        return False, False
    gate = evidence.get("r0_gate", {})
    count = gate.get("valid_distinct_source_cases", 0)
    effective = (_at(count, PILOT["min_usefulness_episodes"], lambda a, b: a >= b)
                 and _at(gate.get("median_ascent_minus_center"), 0., lambda a, b: a > b)
                 and _at(gate.get("ascent_greater_than_random_fraction"), .50, lambda a, b: b < a <= 1.))
    actor = evidence.get("gradient_path", {})
    connected = (_at(actor.get("viable_actor_cases"), PILOT["min_viable_actor_source_episodes"], lambda a, b: a >= b)
                 and _at(actor.get("actor_parameter_gradient_l2", {}).get("p50"), 0., lambda a, b: a > b)
                 and _at(actor.get("issued_jacobian_ascent_jvp_l2", {}).get("p50"), 0., lambda a, b: a > b))
    return bool(effective), bool(connected)


def evaluate_readiness(protocol, oracle, prediction, gradient, usefulness, *, binding, formal_policy=None,
                       formal_prediction=None, formal_gradient=None, formal_usefulness=None):
    """Decide H1/H2 readiness independently; add formal H4 only with full evidence."""
    keys = ("model_sha256", "actor_sha256", "reference_sha256", "scene_sha256", "oracle_sha256")
    registered = protocol.get("development_binding", {})
    if (not all(_hash(binding.get(key)) for key in keys) or protocol.get("schema") != SCHEMA
            or protocol.get("level1") != PILOT or protocol.get("level1_forecast") != LEVEL1
            or registered.get("split") != "development" or not _hash(registered.get("development_data_sha256"))
            or registered.get("reference_sha256") != binding["reference_sha256"]):
        raise ValueError("Readiness input does not match the frozen preregistration")
    oracle_pass = (isinstance(oracle, dict) and digest(oracle) == binding["oracle_sha256"]
                   and oracle.get("status") == "PASS" and oracle.get("numeric_gate") is True
                   and oracle.get("split") in ("development", "independent") and oracle.get("chosen_k") in (1, 2, 5, 10)
                   and not oracle.get("missing_modes") and _at(oracle.get("valid_controls"), 1, lambda a, b: a >= b)
                   and oracle.get("raw_substeps") == 10 * oracle.get("valid_controls")
                   and oracle.get("resolutions", {}).get(str(oracle.get("chosen_k")), {}).get("numeric_gate") is True)
    short = {}
    forecast_matched, gradient_matched = _match(prediction, binding), _match(gradient, binding)
    for h in SHORT_HORIZONS:
        key = str(h)
        forecast = prediction.get("horizons", {}).get(key, {}) if forecast_matched else {}
        action = gradient.get("horizons", {}).get(key, {}).get("groups", {}) if gradient_matched else {}
        side_notes = []

        def tested(row):
            return (row.get("nonfinite_model_response") == 0 and _at(
                row.get("compared_distinct_episodes"), PILOT["min_response_episodes_per_object_channel"],
                lambda a, b: a >= b) and _at(row.get("direction_agreement"), .60, lambda a, b: b <= a <= 1.)
                and _at(row.get("cosine_median"), .30, lambda a, b: b <= a <= 1.))

        for side in ("left", "right"):
            for channel in OBJECT_RESPONSE_FLOORS:
                if not tested(action.get(side, {}).get(channel, {})):
                    side_notes.append(f"{side}/{channel}")
        useful, actor = _pilot_usefulness(usefulness.get(key), binding, h)
        total = forecast.get("denominators", {}).get("all", 0)
        wrench_ok = (forecast.get("explicit_wrench_output") is False or (
            forecast.get("explicit_wrench_output") is True and forecast.get("nonfinite_wrench_cases") == 0 and total > 0
            and _at(forecast.get("large_unloaded_hand_wrench_cases"), total * .05, lambda a, b: 0 <= a <= b)))
        checks = dict(oracle=oracle_pass, forecast=forecast_matched and _forecast(prediction, h, LEVEL1[key]),
                      independent_forecast_episodes=_at(forecast.get("observed_episodes"), 24, lambda a, b: a >= b),
                      no_divergence=forecast.get("divergence_cases") == 0,
                      wrench_sanity=wrench_ok,
                      measurable_pooled_actual_response=all(tested(action.get("all", {}).get(channel, {}))
                                                           for channel in OBJECT_RESPONSE_FLOORS),
                      paired_real_reward_usefulness=useful, actor_to_issued_command=actor)
        short[key] = dict(passed=all(checks.values()), checks=checks, low_trust_groups=side_notes)
    permitted = [h for h in SHORT_HORIZONS if short[str(h)]["passed"]]
    fp = formal_prediction or {}
    fg = formal_gradient or {}
    fu = formal_usefulness or {}
    native = formal_policy or {}
    formal = dict(oracle=oracle_pass,
                  forecast=_match(fp, binding) and all(_forecast(fp, h, limits) for h, limits in PREDICTION_LIMITS.items()),
                  action_gradient=_match(fg, binding) and fg.get("horizons", {}).get("4", {}).get("pass") is True,
                  reward_usefulness=_match(fu, binding) and fu.get("horizon_control_intervals") == 4
                  and fu.get("reward_usefulness_pass") is True and fu.get("actor_command_gradient_pass") is True,
                  independent_updated_native=_match(native, binding) and native.get("backend") == "Native MuJoCo"
                  and native.get("gravity_g") == 1. and native.get("observed_control_intervals") == 640
                  and native.get("real_actor_updates", 0) > 0 and native.get("passed") is True)
    level2 = all(formal.values())
    level = 2 if level2 else 1 if permitted else 0
    return dict(schema=SCHEMA, readiness_protocol_sha256=digest(protocol), binding=binding,
                level=level, status={0: "MODEL_WARMUP", 1: "PILOT_ONLINE_COTRAINING", 2: "FULL_MODEL_QUALIFICATION"}[level],
                passed_short_horizons=permitted, selected_pilot_horizon=max(permitted, default=None),
                candidate_formal_horizon=4 if level2 else None, short_horizons=short, formal_checks=formal,
                critic_real_only_permitted=True, imagined_actor_permitted=bool(permitted or level2))
