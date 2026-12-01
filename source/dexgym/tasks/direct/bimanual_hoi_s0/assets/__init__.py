"""Reproducible floating Hand2.2 and Cube1 assets for V1-A."""

__all__ = ["SOURCE_XML", "build_scene", "joint_manifest", "load_model", "validate_assets"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import build_assets

    return getattr(build_assets, name)
