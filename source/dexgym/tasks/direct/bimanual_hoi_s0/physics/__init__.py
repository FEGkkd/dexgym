"""Physical environment interface and backend selection."""

from .contract import HAND_REGIONS, Contact, ContactReport, InitialState, Layout, PhysicsState, object_contact_regions
from .native import NativePhysics
from .wrist_control import CONTROL_DT, PHYSICS_DT, SUBSTEPS


__all__ = [
    "CONTROL_DT", "PHYSICS_DT", "SUBSTEPS", "HAND_REGIONS", "Contact", "ContactReport",
    "InitialState", "Layout", "NativePhysics", "PhysicsState", "WarpPhysics", "object_contact_regions",
]


def __getattr__(name):
    if name == "WarpPhysics":
        from .warp import WarpPhysics

        return WarpPhysics
    raise AttributeError(name)
