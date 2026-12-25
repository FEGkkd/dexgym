import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

CORE = Path(__file__).resolve().parents[2] / "scripts/bimanual_hoi_s0/core"
spec = importlib.util.spec_from_file_location("core_settings", CORE / "core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


@pytest.mark.parametrize("task,run", [("turn", "new1_n3"), ("hands", "take6_r17_press"), ("turn", "new1_fc")])
def test_recorded_runs_are_the_shared_settings_plus_their_named_changes(task, run):
    s = core.compose(task, CORE / f"runs/{run}.toml")
    assert core.differences(s, *core.recorded(CORE / f"recorded/{run}.args")) == []


def test_a_setting_the_code_does_not_read_is_refused():
    with pytest.raises(SystemExit, match="DEXGYM_FINGER_ZEROS"):
        core.compose("turn", changes=[("DEXGYM_FINGER_ZEROS", "-3,3", "typo")])
    with pytest.raises(SystemExit, match="rotation-precison"):
        core.compose("turn", changes=[("rotation-precison", [0.3, 20], "typo")])


def test_a_layer_cannot_quietly_replace_a_shared_setting(tmp_path):
    (tmp_path / "x.toml").write_text('[switches]\nDEXGYM_ACTION_MASK = "0.3,5,5"\n')
    with pytest.raises(SystemExit, match="already set in shared"):
        core.compose("turn", tmp_path / "x.toml")
    (tmp_path / "y.toml").write_text('[changes]\nDEXGYM_ACTION_MASK = ["0.3,5,5", ""]\n')
    with pytest.raises(SystemExit, match="needs a reason"):
        core.compose("turn", tmp_path / "y.toml")


def test_verify_finds_a_setting_that_did_not_take_effect(tmp_path):
    s, out = core.compose("turn"), tmp_path / "run"
    line = core.command(s, "run", SimpleNamespace(task="turn", iterations=None, warm=None))[1]
    flags = core.parse_flags(line)
    Path(f"{out}.settings.json").write_text(json.dumps(dict(switches=s.switches, trainer=flags)))
    identity = dict(physical=dict(num_envs=12288), learner=dict(horizon=32, wm_batch=2048, wm_batches=10, buffer_steps=1000, max_iterations=17000),
                    cube1_reference=dict(clip=flags["clip"][0]), training_rotation_termination_deg=45.0, rotation_precision=dict(weight=.3, sigma_deg=20.),
                    position_precision=dict(weight=.15, sigma_mm=10.), rotation_recovery=dict(weight=.2, sigma_deg=45.), object_smoothness=dict(a=.25, b=1., c=.03))
    out.mkdir()

    def record(switches, **learner):
        (out / "manifest.json").write_text(json.dumps(dict(runtime=dict(switches=switches), identity=identity | dict(learner=identity["learner"] | learner))))
        return core.verify(out)

    assert record(s.switches | {"DEXGYM_PYTHON": "/somewhere"}) == 0 and Path(f"{out}.verified").exists()
    # the stale copy of a launch script on 2026-12-25 left the localisation noise at its old value
    assert record(s.switches | {"DEXGYM_VISION_RANGES": "0.84,1.2,0,2,2"}) == 1
    assert "DEXGYM_VISION_RANGES: asked 0.84,1.2,0,1,1.2, in effect 0.84,1.2,0,2,2" in Path(f"{out}.SETTINGS_DIFFER").read_text()
    assert record(s.switches, horizon=16) == 1


def test_what_chris_fixed_and_what_belongs_to_an_object_stay_in_their_layers():
    shared = core.Settings()
    shared.layer(CORE / "shared.toml", "shared")
    assert shared.trainer["num-envs"] == [12288] and shared.trainer["horizon"] == [32]
    assert shared.switches["DEXGYM_ACTION_MASK"] == "0.15,5,5"
    own = ("BLOCK_EDGES", "FINGER_FRICTION", "FINGER_GRIP", "DOMAIN_MASS", "LOADED_CONTACT", "ARM_SPEED", "RESET_BANK")
    assert not [name for name in own if "DEXGYM_" + name in shared.switches] and "reset-focus" not in shared.trainer
    for task in ("turn", "hands"):
        low, _ = map(float, core.compose(task).switches["DEXGYM_FINGER_FRICTION"].split(","))
        assert low * .8 >= .2 - 1e-9  # chris: 0.2 is the floor, only a slipping moment may go below


def test_the_actor_learning_rate_can_change_during_a_run():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1G_ACTOR_LR
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.stages import apply_stage

    optimizer = SimpleNamespace(param_groups=[dict(lr=V1G_ACTOR_LR)])
    engine = SimpleNamespace(task=SimpleNamespace(physical=SimpleNamespace()), optimizers_for=lambda name: [optimizer] if name == "actor" else [])
    assert apply_stage(engine, dict(at=5500, actor_lr_scale=.25)) == dict(actor_lr_scale=.25)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(.25 * V1G_ACTOR_LR)
    with pytest.raises(ValueError):
        apply_stage(engine, dict(at=1, actor_lr_scale=0.))
