"""Block sizes and the glove's thickness act on geom_size: they work for the block and are refused for every other object."""

import mujoco
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.assets.object_assets import REMOTE_CONTROL_SHELL_ASSET_ID, load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import NativeBatch


def test_the_block_changes_its_size():
    batch = NativeBatch(load_model(), 1)
    geom = batch.layout.object_geom_id
    before = batch.model.geom_size[geom].copy()
    batch.set_block_edges(torch.tensor([[4., 2.]]), 4.)
    assert batch.model.geom_size[geom] - before == pytest.approx([.002, .002, .001])


def test_another_object_is_refused():
    batch = NativeBatch(mujoco.MjModel.from_xml_path(str(load_object_asset(REMOTE_CONTROL_SHELL_ASSET_ID).scene_path)), 1)
    with pytest.raises(ValueError, match="one box"):
        batch.set_block_edges(torch.tensor([[4., 4.]]), 4.)
