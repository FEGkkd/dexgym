from types import SimpleNamespace

import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1G_ACTOR_LR
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.stages import apply_stage


def test_a_stage_lowers_the_actor_learning_rate():
    optimizer = SimpleNamespace(param_groups=[dict(lr=V1G_ACTOR_LR)])
    engine = SimpleNamespace(task=SimpleNamespace(physical=SimpleNamespace()), optimizers_for=lambda name: [optimizer] if name == "actor" else [])
    assert apply_stage(engine, dict(at=5500, actor_lr_scale=.25)) == dict(actor_lr_scale=.25)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(.25 * V1G_ACTOR_LR)
    with pytest.raises(ValueError):
        apply_stage(engine, dict(at=1, actor_lr_scale=0.))
