"""The object's shape for the policy and the value network (DEXGYM_OBJECT_POINTS=256, off by default, wrist-frame observation only).

A fixed set of points on the object's surface (farthest-point sampling on the mesh, coordinates only: no faces, edges or normals are
marked) is placed where the policy believes the object to be: the newest measured object pose in each wrist frame is already part of the
observation, with its noise and delay, so the points are computed from those 2 x 9 columns inside the network.  Nothing is added to the
observation, the replay or the world model, an imagined step moves the points with the imagined pose, and the robot needs no new sensor.
Every point goes through one small network, the largest value per channel is kept (PointNet), and each hand gets WIDTH numbers; both hands
share the weights and carry a left/right mark.  They enter the first layer of the policy beside the 1199 columns.

From zero these weights start at random like all others (chris, 2026-12-26 18:19: one policy with points from iteration 0).  A policy
trained without points gets zero weights there and acts exactly the same at first, but then it hardly learns to look: in new1_p256, 5000
iterations on from new1_k10@33000, holding the points changed the fingers by 0.01 deg.  Scaling the numbers up was refused (chris 18:17).

What to press and where is not told: chris, 2026-12-26, does not want distances to the surface, normals or edges in the observation.
The points are a function of the pose while the object is always the same; for several objects they are what tells them apart.

Memory: keeping all 256 points of 32 imagined steps x 1024 rows for the backward pass would take about 25 GB per network.  The largest
value passes the gradient to one point per channel only, so these are found first without a gradient and only they are computed again.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..mdp import OBSERVATION_GROUPS, WRIST_OBS

OBJECT_POINTS = int(os.environ.get("DEXGYM_OBJECT_POINTS") or 0)
if OBJECT_POINTS and (not WRIST_OBS or not 16 <= OBJECT_POINTS <= 2048):
    raise ValueError("DEXGYM_OBJECT_POINTS=16..2048 needs DEXGYM_WRIST_OBS=1")
SCALE_M = .05  # fixed, never measured in the training: a point 5 cm away reads 1
HIDDEN, CHANNELS, WIDTH = 64, 128, 32
ROWS_AT_ONCE = 1024  # observations per search for the largest values: 256 MB with 256 points


def newest_object_columns():
    """Where the observation holds the newest measured object pose (position, first two columns of its rotation) in the left and right wrist."""
    start, found = 0, []
    for name, size in OBSERVATION_GROUPS:
        if name in ("left_object_history", "right_object_history"):
            found.append(slice(start, start + 9))
        start += size
    if len(found) != 2:
        raise ValueError("The object's points need the wrist-frame observation")
    return tuple(found)


def architecture(count):
    return {"count": count, "scale_m": SCALE_M, "layers": [3, HIDDEN, CHANNELS], "pooling": "max", "per_hand": WIDTH, "activation": "ELU"}


def surface_points(vertices, faces, count, *, candidates=40000):
    """COUNT points spread as evenly as possible over a triangle mesh, the same ones every time (metres, object coordinates)."""
    rng = np.random.default_rng(0)
    corner = np.asarray(vertices, np.float64)[np.asarray(faces)]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=-1)
    u, v = np.sqrt(rng.random(candidates)), rng.random(candidates)
    triangle = corner[rng.choice(len(corner), candidates, p=area / area.sum())]
    dense = (1. - u)[:, None] * triangle[:, 0] + (u * (1. - v))[:, None] * triangle[:, 1] + (u * v)[:, None] * triangle[:, 2]
    dense = np.concatenate((np.unique(corner.reshape(-1, 3), axis=0), dense))  # the mesh's own corners belong to the outline
    chosen = [int(np.linalg.norm(dense - dense.mean(0), axis=-1).argmax())]
    nearest = np.full(len(dense), np.inf)
    for _ in range(count - 1):
        nearest = np.minimum(nearest, np.linalg.norm(dense - dense[chosen[-1]], axis=-1))
        chosen.append(int(nearest.argmax()))
    return dense[chosen].astype(np.float32)


def object_surface_points(model, count):
    """The points of the object of a MuJoCo scene, from its visual mesh."""
    from scipy.spatial.transform import Rotation

    from ..physics.contract import Layout

    geom = Layout(model).object_visual_geom_id
    mesh = int(model.geom_dataid[geom])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    vertices = Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(vertices) + model.geom_pos[geom]
    return surface_points(vertices, model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]], count)


class ObjectPointNet(nn.Module):
    """Observation (..., 1199) -> what the shape adds to the first layer of a policy or value network (..., out)."""

    def __init__(self, count, out):
        super().__init__()
        self.columns = newest_object_columns()
        self.register_buffer("points", torch.zeros(count, 3))
        with torch.random.fork_rng(devices=[]):  # the other networks start from the same weights with and without points
            torch.manual_seed(20261226)
            self.first, self.second = nn.Linear(3, HIDDEN), nn.Linear(HIDDEN, CHANNELS)
            self.squeeze = nn.Linear(CHANNELS + 2, WIDTH)
            self.enter = nn.Linear(2 * WIDTH, out, bias=False)
        self.register_buffer("hands", torch.eye(2), persistent=False)

    def placed(self, obs):
        """The points in the left and right wrist frame, in units of SCALE_M: (..., 2, count, 3)."""
        seen = torch.stack(tuple(obs[..., columns] for columns in self.columns), dim=-2)
        position, x, y = seen.split(3, dim=-1)
        axes = torch.stack((x, y, torch.linalg.cross(x, y, dim=-1)), dim=-2)
        return (position.unsqueeze(-2) + self.points @ axes) / SCALE_M

    def _largest(self, placed):
        """Which point gives the largest value of every channel: (rows, 2, CHANNELS). No gradient."""
        first, second = self.first, self.second
        hidden = F.elu(F.linear(placed, first.weight.detach(), first.bias.detach()))
        return F.linear(hidden, second.weight.detach()).argmax(dim=-2)

    def features(self, obs):
        rows = obs.reshape(-1, obs.shape[-1])
        placed = self.placed(rows)
        still = placed.detach()
        largest = (self._largest(still) if len(rows) <= ROWS_AT_ONCE else
                   torch.cat(tuple(self._largest(part) for part in still.split(ROWS_AT_ONCE))))
        chosen = placed.gather(-2, largest.unsqueeze(-1).expand(*largest.shape, 3))  # (rows, 2, CHANNELS, 3): each channel's own point
        hidden = F.elu(self.first(chosen), inplace=True)  # in place: one copy kept for the backward pass instead of two
        value = F.elu((hidden * self.second.weight).sum(-1) + self.second.bias)
        hands = self.hands.expand(len(rows), 2, 2)
        return F.elu(self.squeeze(torch.cat((value, hands), dim=-1))).reshape(*obs.shape[:-1], 2 * WIDTH)

    def forward(self, obs):
        return self.enter(self.features(obs))


def through(net, first):
    """The rest of a Sequential after its first layer."""
    for layer in list(net)[1:]:
        first = layer(first)
    return first


def add_object_points(modules, optimizers, live):
    """Let a policy and a value network trained without points read them: fresh point networks behind ZERO weights, no optimizer history."""
    if not OBJECT_POINTS or any(name.startswith("object_points.") for name in modules["actor"]):
        return False
    for name in ("actor", "critic"):
        fresh = {key: value.detach().cpu().clone() for key, value in live[name].state_dict().items() if key.startswith("object_points.")}
        fresh["object_points.enter.weight"].zero_()
        modules[name] = dict(modules[name]) | fresh
        (group,), count = optimizers[name]["param_groups"], sum(1 for _ in live[name].parameters())
        known = len(group["params"])
        if group["params"] != list(range(known)) or known + sum(1 for _ in live[name].object_points.parameters()) != count:
            raise ValueError(f"Unexpected optimizer layout of the {name}")
        group["params"] = list(range(count))
    return True
