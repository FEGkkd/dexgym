"""Open the audited Remote Controller scene and solver-compatible reference."""

import json
from pathlib import Path

from ..assets import load_remote_control_asset
from ..cube1_reward_ab import shared_starts
from ..physics.contract import Layout
from ..reference import collision_geometry
from ..reference.loader import OBJECT_ASSET_ID, V1G_REFERENCE_SHA256S, Reference
from ..reference.rsi import layout_joint_names


DATA_DIRECTORY = Path("data/hoi/processed/remote_control_0820_take01")
REFERENCE_PATH = DATA_DIRECTORY / "reference_solver_compatible.npz"
QUALIFICATION_PATH = DATA_DIRECTORY / "rsi_qualification_solver_compatible.json"


def open_scene(reference_path, qualification_path):
    # DEXGYM_REMOTE_COLLISION selects the single hard shell (default) or the original 165 convex parts.
    asset = load_remote_control_asset(OBJECT_ASSET_ID)
    model = asset.load_model()
    names = layout_joint_names(Layout(model, asset))
    reference = Reference.load(reference_path, model_joint_names=names)
    if reference.sha256 not in V1G_REFERENCE_SHA256S:
        raise ValueError("V1-G requires the audited solver-compatible reference")
    # RSI geometry screening uses penetration depths measured on the selected collision model.
    reference = collision_geometry.apply(reference, asset)
    # Qualifications made before the hard-shell variant carry no asset id and belong to the 165-part scene.
    qualified_on = json.loads(Path(qualification_path).read_text()).get("collision_geometry", {}).get(
        "asset_id", OBJECT_ASSET_ID)
    if qualified_on != asset.asset_id:
        raise ValueError("The RSI qualification was measured on another Remote Controller collision model")
    starts = shared_starts(qualification_path, reference)
    if 0 not in starts or reference.control_intervals != 1232:
        raise ValueError("The qualification must include frame zero of the full reference")
    return asset, model, reference, starts
