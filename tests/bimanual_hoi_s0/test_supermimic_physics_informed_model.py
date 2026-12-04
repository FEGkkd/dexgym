"""Architecture and contact-target checks for the V1-E.2 ablations."""

from types import SimpleNamespace

import mujoco
import torch

from dexgym.algorithms.supermimic.dex_reference.networks import WorldModel
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import DELTA_DIM, STATE_DIM, STATE_SLICES, HybridStateCodec
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.contact_geometry import CONTACT_DYNAMICS_DIM, CONTACT_GEOMETRY_MODE
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.losses import (
    group_wrench_targets, paired_rollout_loss, wrench_loss,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.model import install_physics_informed_model
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import CubeTask


def _model_fixture():
    scene = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option timestep=".002" integrator="implicitfast"/>
          <worldbody>
            <body name="cube1">
              <freejoint/>
              <geom type="box" size=".025 .025 .05" mass=".06973"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    geometry = SimpleNamespace(box_center=torch.zeros(3), box_half_size=torch.tensor([.025, .025, .05]))
    codec = HybridStateCodec(geometry)
    baseline = WorldModel(CONTACT_DYNAMICS_DIM, 12, codec, 64, torch.full((DELTA_DIM,), .001),
                          hidden=(16, 16), amp=False)
    optimizer = torch.optim.Adam(baseline.parameters(), lr=.001)
    physical = SimpleNamespace(model=scene, batch=SimpleNamespace(layout=SimpleNamespace(object_body_id=1)))
    task = SimpleNamespace(physical=physical, contact_geometry_mode=CONTACT_GEOMETRY_MODE)
    engine = SimpleNamespace(wm=baseline, task=task, device=torch.device("cpu"),
                             cfg=SimpleNamespace(seed=49, compile=False), optimizers={"wm": optimizer},
                             optimizers_for=lambda _: (optimizer,))
    batch = 3
    state = torch.zeros(batch, STATE_DIM)
    orientation = torch.eye(3).flatten()
    state[:, STATE_SLICES["object_rotation"]] = orientation
    state[:, STATE_SLICES["wrist_rotation"]] = orientation.repeat(2)
    issued = torch.zeros(batch, 64)
    issued[:, 46:] = orientation.repeat(2)
    dynamics = torch.zeros(batch, CONTACT_DYNAMICS_DIM)
    dynamics[:, :STATE_DIM] = state
    dynamics[:, STATE_DIM:STATE_DIM + 24] = issued[:, 40:]
    dynamics[:, STATE_DIM + 24:STATE_DIM + 27] = torch.tensor([0., 0., -9.81])
    return engine, state, issued, dynamics


def test_training_groups_preserve_impulse_and_require_all_substeps():
    force = torch.arange(2 * 10 * 2 * 6, dtype=torch.float32).reshape(2, 10, 2, 6)
    valid = torch.ones(2, 10, dtype=torch.bool)
    contact = force[..., 0] > 30
    expected = force.sum(1) * .002
    for k in (1, 2, 5, 10):
        target, available, fraction = group_wrench_targets(force, valid, segments=k, contact_10=contact)
        torch.testing.assert_close(target.sum(1) * (.02 / k), expected)
        torch.testing.assert_close(fraction.mean(1), contact.float().mean(1))
        assert bool(available.all())
    valid[0, 3] = False
    target, mask, fraction = group_wrench_targets(force, valid, segments=5, contact_10=contact)
    assert not mask[0, 1].any()
    assert not target[0, 1].any()
    assert not fraction[0, 1].any()
    assert mask[1].all()


def test_wrench_supervision_preserves_delta_and_pretrained_optimizer():
    engine, state, issued, dynamics = _model_fixture()
    baseline = engine.wm
    weight = baseline.net[-1].weight
    baseline(state, issued, dynamics)[0].sum().backward()
    engine.optimizers["wm"].step()
    optimizer_step = engine.optimizers["wm"].state[weight]["step"].clone()
    old_state, old_contact = baseline(state, issued, dynamics)
    hybrid = install_physics_informed_model(engine, "b", segments=5)
    state_b, contact_b, auxiliary = hybrid.forward_with_aux(state, issued, dynamics)
    torch.testing.assert_close(state_b, old_state, rtol=0., atol=0.)
    torch.testing.assert_close(contact_b, old_contact, rtol=0., atol=0.)
    torch.testing.assert_close(engine.optimizers["wm"].state[weight]["step"], optimizer_step)
    assert hybrid.net[-1].weight is weight and hybrid.norm is baseline.norm
    target = torch.zeros_like(auxiliary["wrench"])
    target[:, :, 1, 0] = 1.
    active = target.ne(0).any(-1)
    loss, stats = wrench_loss(auxiliary, target, torch.ones_like(active), contact=active.float())
    loss.backward()
    assert stats["loaded_segments_by_hand"].tolist() == [0, 15]
    assert torch.isfinite(hybrid.wrench_head.weight.grad).all()
    assert bool(hybrid.wrench_head.weight.grad.ne(0).any())


def test_physics_models_integrate_gravity_and_enforce_residual_norm_caps():
    for variant in ("c0", "c1"):
        engine, state, issued, dynamics = _model_fixture()
        model = install_physics_informed_model(engine, variant, segments=5)
        response, _, auxiliary = model.forward_with_aux(state, issued, dynamics)
        assert model.delta_dim == 80 and response.shape == state.shape
        assert not auxiliary["residual_wrench"].any()
        torch.testing.assert_close(response[:, STATE_SLICES["object_linear_velocity"]][:, 2],
                                   torch.full((len(state),), -.02 * 9.81))
        if variant == "c1":
            with torch.no_grad():
                model.residual_head.bias.fill_(100.)
            response, _, auxiliary = model.forward_with_aux(state, issued, dynamics)
            residual = auxiliary["residual_wrench"]
            assert residual[..., :3].norm(dim=-1).max() <= .200001
            assert residual[..., 3:].norm(dim=-1).max() <= .005001
        response[:, STATE_SLICES["object_linear_velocity"]].sum().backward()
        assert torch.isfinite(model.wrench_head.bias.grad).all()
        assert model.wrench_head.bias.grad.abs().max() > 0.


def test_paired_rollout_excludes_the_invalid_suffix_and_keeps_signed_wrench_response():
    engine, state, nominal, _ = _model_fixture()
    model = install_physics_informed_model(engine, "b", segments=5)
    task = engine.task
    task.codec = model.codec
    task.simulator_context = torch.tensor([[0., 0., -9.81, .06973, *[0.] * 6]])
    task.world_model_state_loss = CubeTask.world_model_state_loss
    task.replay_auxiliary = CubeTask.replay_auxiliary
    task.dynamics = lambda x, sim, aux: torch.cat((x, aux, sim, x.new_zeros((len(x), 168))), -1)
    issued = nominal[:, None, None, :].expand(-1, 2, 2, -1).clone()
    measured = state[:, None, None, :].expand(-1, 2, 2, -1).clone()
    measured[:, :, 0, STATE_SLICES["object_position"].start] = .002
    issued[0, 1, 1] = float("nan")
    measured[0, 1, 1] = float("nan")
    valid = torch.ones_like(issued[..., 0], dtype=torch.bool)
    support = torch.zeros_like(valid)
    support[..., 0] = True
    wrench = issued.new_zeros((len(state), 2, 2, 5, 2, 6))
    wrench[:, :, 0, :, 1, 0] = 1.
    contact = wrench.ne(0).any(-1)
    loss, stats = paired_rollout_loss(
        engine, dict(start=state, auxiliary=nominal[:, 40:], issued=issued, state=measured, valid=valid,
                     response_valid=support, wrench=wrench, wrench_valid=torch.ones_like(contact),
                     contact=contact.float()),
        keypoint_weight=0., momentum_weight=0.,
    )
    loss.backward()
    assert stats["pair_valid_branch_positions"] == 11
    assert stats["pair_supported_positions"].tolist() == [5, 0]
    assert stats["pair_wrench_response"] > 0.
    assert torch.isfinite(model.wrench_head.bias.grad).all()
