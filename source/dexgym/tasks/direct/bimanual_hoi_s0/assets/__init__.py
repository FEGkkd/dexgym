"""Reproducible floating Hand2.2 and dynamic-object assets."""

__all__ = [
    "SOURCE_XML", "build_scene", "joint_manifest", "load_model", "validate_assets",
    "ObjectAsset", "REMOTE_CONTROL_ASSET_ID", "load_object_asset",
    "REMOTE_CONTROL_SHELL_ASSET_ID", "load_remote_control_asset", "remote_collision_variant",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    if name in ("ObjectAsset", "REMOTE_CONTROL_ASSET_ID", "load_object_asset", "REMOTE_CONTROL_SHELL_ASSET_ID",
                "load_remote_control_asset", "remote_collision_variant"):
        from . import object_assets

        return getattr(object_assets, name)
    from . import build_assets

    return getattr(build_assets, name)
