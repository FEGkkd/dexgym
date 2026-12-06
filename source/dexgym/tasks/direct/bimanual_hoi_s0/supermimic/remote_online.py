"""Open the audited Remote Controller scene and solver-compatible reference."""

from pathlib import Path

from ..assets import load_object_asset
from ..cube1_reward_ab import shared_starts
from ..physics.contract import Layout
from ..reference.loader import OBJECT_ASSET_ID, SOLVER_COMPATIBLE_REFERENCE_SHA256, Reference
from ..reference.rsi import layout_joint_names


DATA_DIRECTORY = Path("data/hoi/processed/remote_control_0820_take01")
REFERENCE_PATH = DATA_DIRECTORY / "reference_solver_compatible.npz"
QUALIFICATION_PATH = DATA_DIRECTORY / "rsi_qualification_solver_compatible.json"


def open_scene(reference_path, qualification_path):
    asset = load_object_asset(OBJECT_ASSET_ID)
    if asset.collision_geom_count != 165:
        raise ValueError("Expected the original 165-part Remote Controller collision asset")
    model = asset.load_model()
    names = layout_joint_names(Layout(model, asset))
    reference = Reference.load(reference_path, model_joint_names=names)
    if reference.sha256 != SOLVER_COMPATIBLE_REFERENCE_SHA256:
        raise ValueError("V1-G requires the audited solver-compatible reference")
    starts = shared_starts(qualification_path, reference)
    if 0 not in starts or reference.control_intervals != 1232:
        raise ValueError("The qualification must include frame zero of the full reference")
    return asset, model, reference, starts
