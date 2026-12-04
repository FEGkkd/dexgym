from copy import deepcopy
from types import SimpleNamespace

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed import cotraining, readiness


def test_short_horizon_open_gate_uses_independent_physics(tmp_path):
    reference = "a" * 64
    model, actor, scene = "b" * 64, "c" * 64, "d" * 64
    oracle = {"status": "PASS", "numeric_gate": True, "split": "independent", "chosen_k": 5,
              "missing_modes": [], "raw_substeps": 1000, "valid_controls": 100,
              "resolutions": {"5": {"numeric_gate": True}}}
    identity = {"model_sha256": model, "actor_sha256": actor, "reference_sha256": reference,
                "scene_sha256": scene, "oracle_sha256": readiness.digest(oracle)}
    protocol = readiness.freeze_protocol(tmp_path / "frozen.json", development_binding={
        "split": "development", "reference_sha256": reference, "development_data_sha256": "e" * 64})
    forward = {"observed_episodes": 30, "divergence_cases": 0, "explicit_wrench_output": False,
               "predictors": {"world_model": {"all": {
                   name: {"p95": limit, "nonfinite": 0} for name, limit in readiness.LEVEL1["2"].items()}}}}
    response = {"compared_distinct_episodes": 12, "direction_agreement": .6, "cosine_median": .3,
                "nonfinite_model_response": 0}
    paired = {"groups": {"all": {"object_rotation": response, "object_position": response}}}
    binding = {"split": "qualification", "model_sha256": model, "actor_sha256": actor}
    usefulness = {"protocol": "matched_open_loop_one_pulse_contact_e2", "split": "qualification",
                  "horizon_control_intervals": 2, "reference_sha256": reference,
                  "evaluated_wm_sha256": model, "evaluated_actor_sha256": actor, "source_actor_sha256": actor,
                  "current_policy_source_only": True, "usefulness_registration_sha256": "f" * 64,
                  "r0_gate": {"valid_distinct_source_cases": 24, "median_ascent_minus_center": 1e-5,
                              "ascent_greater_than_random_fraction": .53},
                  "gradient_path": {"viable_actor_cases": 24, "actor_parameter_gradient_l2": {"p50": .1},
                                    "issued_jacobian_ascent_jvp_l2": {"p50": .002}}}
    prediction = dict(binding, horizons={"2": forward})
    gradient = dict(binding, horizons={"2": paired})
    report = readiness.evaluate_readiness(protocol, oracle, prediction, gradient, {"2": usefulness}, binding=identity)
    assert report["level"] == 1
    assert report["selected_pilot_horizon"] == 2
    assert report["candidate_formal_horizon"] is None
    assert report["short_horizons"]["2"]["low_trust_groups"]
    assert not report["short_horizons"]["1"]["passed"]
    for field, bad in (
        ("r0_gate", dict(usefulness["r0_gate"], valid_distinct_source_cases=23)),
        ("r0_gate", dict(usefulness["r0_gate"], ascent_greater_than_random_fraction=.5)),
        ("source_actor_sha256", "1" * 64),
    ):
        bad_value = usefulness | {field: bad}
        blocked = readiness.evaluate_readiness(protocol, oracle, prediction, gradient, {"2": bad_value}, binding=identity)
        assert blocked["level"] == 0
        assert blocked["critic_real_only_permitted"]
        assert not blocked["imagined_actor_permitted"]


def test_real_td_lambda_uses_prereset_timeout_value_and_zeros_failure():
    reward = torch.tensor([[1., 2., 3.], [2., 3., 99.]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    natural = torch.tensor([[False, False, False], [False, True, False]])
    failed = torch.tensor([[False, False, False], [False, False, False]])
    truncated = torch.tensor([[False, False, True], [False, False, False]])
    same_episode_next = torch.tensor([[True, True, False], [True, False, False]])
    successor = torch.tensor([[4., 5., 6.], [7., 99., 99.]])
    args = (reward, valid, natural, failed, truncated, same_episode_next, successor)
    targets = cotraining._true_returns(*args, gamma=.9, lam=1.)
    assert torch.allclose(targets[0], torch.tensor([9.604, 9.56, 8.4]))
    assert torch.allclose(targets[1], torch.tensor([4.7, 3., 0.]))
    targets = cotraining._true_returns(*args, gamma=.9, lam=1., zero_tail=True)
    assert torch.allclose(targets[0], torch.tensor([5.23, 4.7, 3.]))


def test_wm_ema_tracks_parameter_updates_but_copies_normalizers():
    model = torch.nn.Linear(2, 1, bias=False)
    model.register_buffer("normalizer_count", torch.tensor(1))
    with torch.no_grad():
        model.weight.zero_()
    ema = cotraining.WorldModelEMA(model, .5)
    with torch.no_grad():
        model.weight.fill_(4.)
        model.normalizer_count.fill_(17)
    ema.update(model, steps=2)
    assert torch.allclose(ema.model.weight, torch.full_like(model.weight, 3.))
    assert ema.model.normalizer_count == 17
    assert ema.state_dict()["optimizer_steps_seen"] == 2
    assert ema.state_dict()["refreshes"] == 1


def test_frozen_qualified_model_backpropagates_without_critic_updates():
    class Task:
        contact_dim = 1

        def decode_memory(self, value):
            return value

        def imagination_start_mask(self, memory, horizon):
            return torch.ones(len(memory), dtype=torch.bool)

        def context(self, state, memory, aux, sim):
            return state

        def policy_observation(self, state, memory, aux):
            return state

        def critic(self, context):
            return context

        def control_target(self, raw, memory, bias):
            return raw, raw

        def dynamics(self, state, sim, aux):
            return state

        def torque(self, state, command, sim):
            return None

        def reward(self, state, memory, action, target, contacts, torque):
            return state[:, 0], None, None

        def imagination_done(self, outcome):
            return torch.zeros(3)

        def advance_memory(self, state, memory, action, target, outcome, goal):
            return memory

        def imagine_push(self, state, memory, aux):
            return state, aux

    class WM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.coefficient = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, state, issued, dynamics):
            return state + issued * self.coefficient, issued

    actor = torch.nn.Linear(1, 1)
    model = WM()
    fixed = deepcopy(model)
    optimizer = torch.optim.SGD(actor.parameters(), lr=.001)
    observation = torch.ones((3, 1))

    def apply(name, _, gradients):
        assert name == "actor"
        for parameter, gradient in zip(actor.parameters(), gradients, strict=True):
            parameter.grad = gradient
        optimizer.step()

    learner = SimpleNamespace(
        task=Task(), actor=actor, wm=model, cfg=SimpleNamespace(gamma=.99),
        apply_gradients=apply, sample_starts=lambda: dict(
            x=observation, m=observation, aux=observation, sim_context=observation))
    frozen_actor = deepcopy(actor).requires_grad_(False)
    original = actor.weight.detach().clone()
    report = cotraining._actor_bptt(
        learner, fixed, frozen_actor, None, 1, cotraining.CoTrainingConfig(), allow_imagined_critic=False)
    assert report["actor_gradient_norm"] > 0
    assert report["bootstrap_weight"] == 0
    assert report["imagined_critic_optimizer_steps"] == 0
    assert torch.all(actor.weight > original)
    assert model.coefficient.grad is None
    assert fixed.coefficient.grad is None
