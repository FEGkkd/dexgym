"""Physical environment interface and backend selection."""

from .contract import Contact, ContactReport, InitialState, Layout, PhysicsState
from .native import NativePhysics
from .wrist_control import CONTROL_DT, PHYSICS_DT, SUBSTEPS


__all__ = [
    "CONTROL_DT", "PHYSICS_DT", "SUBSTEPS", "Contact", "ContactReport",
    "InitialState", "Layout", "NativePhysics", "PhysicsState", "WarpPhysics",
]


def __getattr__(name):
    if name == "WarpPhysics":
        from .warp import WarpPhysics

        return WarpPhysics
    raise AttributeError(name)
