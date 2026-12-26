"""Load dynamic-object assets and verify the reference scene provenance."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import mujoco


REMOTE_CONTROL_ASSET_ID = "remote_control-a40d7079b9ab"
REMOTE_CONTROL_SCENE_SHA256 = "a80c4a4d1bd92133a0c665c60124476bad9f14d5d184e63c9ff933cbf52bdece"
REMOTE_CONTROL_SHELL_ASSET_ID = "remote_control_shell-6875cdd985b6"
REMOTE_COLLISION_VARIANTS = {"convex165": REMOTE_CONTROL_ASSET_ID, "shell": REMOTE_CONTROL_SHELL_ASSET_ID}
REMOTE_COLLISION_ENV = "DEXGYM_REMOTE_COLLISION"
ASSETS = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ObjectAsset:
    """Names, geometry and metadata for one free object in the hand scene."""

    asset_id: str
    metadata_path: Path
    scene_path: Path | None = None
    manifest_path: Path | None = None
    body_name: str = "cube1"
    free_joint_name: str = "cube1_free"
    visual_geom_name: str = "cube1_visual"
    primary_collision_geom_name: str = "cube1_collision"
    collision_geom_count: int = 1
    # The asset id the motion reference was authored with. A collision-only variant keeps the
    # reference's object frame, inertia and visual mesh, so it may track the same reference.
    reference_asset_id: str | None = None
    # A registered library object: asset.json, visual mesh and convex parts; ``table`` adds a plane at z = 0.
    library_directory: Path | None = None
    table: bool = False

    @property
    def tracks_reference_asset_id(self):
        return self.asset_id if self.reference_asset_id is None else self.reference_asset_id

    @property
    def metadata(self):
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def verify_files(self):
        """Verify the pinned scene and each named source asset before compilation."""
        if self.manifest_path is None:
            return {}
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest["asset_id"] != self.asset_id or manifest["collision_geom_count"] != self.collision_geom_count:
            raise ValueError("Object asset identity or collider count differs from the manifest")
        if self.asset_id == REMOTE_CONTROL_ASSET_ID and manifest["scene_sha256"] != REMOTE_CONTROL_SCENE_SHA256:
            raise ValueError("Remote-control asset manifest differs from the frozen reference scene digest")
        if self.scene_path is None or manifest["files_sha256"].get(self.scene_path.name) != manifest["scene_sha256"]:
            raise ValueError("Object asset manifest does not bind the simulation scene")
        verified = {}
        for relative_name, expected in manifest["files_sha256"].items():
            relative = Path(relative_name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Object asset path is not relative to the manifest: {relative_name}")
            path = self.manifest_path.parent / relative
            payload = path.read_bytes()
            actual = hashlib.sha256(payload).hexdigest()
            if actual != expected:
                raise ValueError(f"Object asset hash mismatch: {relative_name}")
            verified[relative] = payload
        return verified

    def load_model(self):
        if self.library_directory is not None:
            from .build_assets import load_model

            return load_model(ground=self.table, object_directory=self.library_directory)
        if self.scene_path is None:
            from .build_assets import load_model

            return load_model()
        files = self.verify_files()
        scene = files[Path(self.scene_path.name)].decode("utf-8")
        meshes = {path.name: payload for path, payload in files.items() if path.parent == Path("meshes")}
        return mujoco.MjModel.from_xml_string(scene, meshes)


_LIBRARY_ASSETS = {}


def register_library_asset(directory, *, table):
    """Register one object folder of a clip library for this process and return its asset."""
    directory = Path(directory).resolve()
    record = json.loads((directory / "asset.json").read_text(encoding="utf-8"))
    parts = json.loads((directory / "collision.json").read_text(encoding="utf-8"))["geoms"]
    asset = ObjectAsset(record["asset_id"], directory / "asset.json", collision_geom_count=len(parts),
                        library_directory=directory, table=bool(table))
    if asset.asset_id == "cube1" or asset.asset_id in REMOTE_COLLISION_VARIANTS.values():
        raise ValueError(f"{asset.asset_id} is a built-in asset")
    if _LIBRARY_ASSETS.setdefault(asset.asset_id, asset) != asset:
        raise ValueError(f"{asset.asset_id} is already registered from another folder")
    return asset


def library_asset_digest(asset):
    """SHA-256 over every file that defines the simulated object."""
    directory = asset.library_directory
    record, parts = asset.metadata, json.loads((directory / "collision.json").read_text(encoding="utf-8"))["geoms"]
    digest = hashlib.sha256()
    for name in ("asset.json", "collision.json", record["mesh"], *(part["file"] for part in parts)):
        digest.update(name.encode() + b"\0" + hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()


def load_object_asset(asset_id="cube1"):
    """Resolve the legacy Cube1, the exact remote-control asset or a registered library object by identifier."""
    if asset_id in _LIBRARY_ASSETS:
        return _LIBRARY_ASSETS[asset_id]
    if asset_id == "cube1":
        return ObjectAsset(asset_id, ASSETS / "cube1_physics.json")
    if asset_id == REMOTE_CONTROL_ASSET_ID:
        root = ASSETS / "remote_control"
        return ObjectAsset(
            asset_id,
            root / "nominal_asset.json",
            scene_path=root / "bimanual_remote_control.xml",
            manifest_path=root / "asset_manifest.json",
            collision_geom_count=165,
        )
    if asset_id == REMOTE_CONTROL_SHELL_ASSET_ID:
        root = ASSETS / "remote_control"
        return ObjectAsset(
            asset_id,
            root / "nominal_asset.json",
            scene_path=root / "bimanual_remote_control_shell.xml",
            manifest_path=root / "asset_manifest_shell.json",
            collision_geom_count=1,
            reference_asset_id=REMOTE_CONTROL_ASSET_ID,
        )
    raise ValueError(f"Unknown bimanual HOI object asset: {asset_id}")


def remote_collision_variant_of(asset_id):
    """The variant name of a saved Remote Controller asset id."""
    for name, variant_id in REMOTE_COLLISION_VARIANTS.items():
        if variant_id == asset_id:
            return name
    raise ValueError(f"Unknown Remote Controller asset id: {asset_id}")


def remote_collision_variant():
    """The Remote Controller collision model selected for this process (inherited by evaluation subprocesses)."""
    variant = os.environ.get(REMOTE_COLLISION_ENV, "shell")
    if variant not in REMOTE_COLLISION_VARIANTS:
        raise ValueError(f"{REMOTE_COLLISION_ENV} must be one of {sorted(REMOTE_COLLISION_VARIANTS)}")
    return variant


def load_remote_control_asset(reference_asset_id=REMOTE_CONTROL_ASSET_ID):
    """Load the selected collision variant of the Remote Controller that a reference was authored with."""
    asset = load_object_asset(REMOTE_COLLISION_VARIANTS[remote_collision_variant()])
    if asset.tracks_reference_asset_id != reference_asset_id:
        raise ValueError("The selected collision variant does not belong to the reference object")
    return asset


def graph_object(asset_id):
    """Objects whose learner may capture the world-model update as one CUDA graph: the cube and clip library objects."""
    return asset_id == "cube1" or asset_id in _LIBRARY_ASSETS
