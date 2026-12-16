"""Single-stage A13 policy. Human and robot images are compared at the same cursor."""
import numpy as np
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import orientation_error
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import quat_to_matrix
from mesh_render import render
from tagged_view import N as IMAGE

NUMERIC = 264
CELLS, CH = 64, 384   # 8x8 cells x (128 layer2 + 256 layer3 channels) of ResNet-18, each map adaptive-avg-pooled to 8x8
ENCODER = "r18.ts"     # relation_dino_v1 used dino.ts (DINOv2-S, 6 blocks)
FEAT = CELLS * CH
VISION_BATCH = 128
LABEL = 18
HELD_OUT = ((100, 120), (225, 245), (290, 310))


def relative_labels(object_pose, wrist_pose):
    """Object pose in each wrist frame: (B, 2*(3+6)). Position scaled to 0.1 m."""
    Rw = quat_to_matrix(wrist_pose[..., 3:])                       # (B,2,3,3)
    Ro = quat_to_matrix(object_pose[..., 3:])[:, None]              # (B,1,3,3)
    p = (Rw.transpose(-1, -2) @ (object_pose[:, None, :3] - wrist_pose[..., :3])[..., None])[..., 0] * 10.
    R = Rw.transpose(-1, -2) @ Ro
    six = R[..., :, :2].transpose(-1, -2).flatten(-2)           # first two columns
    return torch.cat((p, six), -1).flatten(1)


def six_to_matrix(six):
    a, b = six[..., :3], six[..., 3:]
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), -1)


def readout_errors(pred, label):
    """Per sample, per wrist: position error (mm), angle error (deg)."""
    pred, label = pred.view(-1, 2, 9), label.view(-1, 2, 9)
    pos = (pred[..., :3] - label[..., :3]).norm(dim=-1) * 100.
    Rp, Rl = six_to_matrix(pred[..., 3:]), six_to_matrix(label[..., 3:])
    cos = (((Rp.transpose(-1, -2) @ Rl).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return pos, torch.rad2deg(torch.acos(cos))


def held_out(index):
    m = torch.zeros_like(index, dtype=torch.bool)
    for a, b in HELD_OUT:
        m |= (index >= a) & (index < b)
    return m


class GridLatent(nn.Module):
    """Per-cell 384 -> 16, then the 8x8x16 map -> 64."""
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(CH, 16), nn.SiLU())
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(CELLS * 16, 128), nn.SiLU(), nn.Linear(128, 64))

    def forward(self, x):
        return self.out(self.cell(x))


def head(n, out):
    return nn.Sequential(nn.Linear(n, 128), nn.SiLU(), nn.Linear(128, out))


class RelationPolicy(nn.Module):
    """encode() supplies exactly one subsequent forward(). Targets stay outside the observation."""

    aux_names = ("aux_goal", "aux_robot", "aux_delta")

    def __init__(self, data, dual, group, device, aux_weight=.1):
        super().__init__()
        if group not in ("R1", "R2"):
            raise ValueError(group)
        self.group, self.aux_weight = group, aux_weight
        self.single_weight = 1. if group == "R1" else .2
        # Keep the immutable encoder and reference bank outside learner snapshots.
        model = torch.jit.load(str(data / ENCODER), map_location=device).eval()
        if any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected a frozen encoder")
        object.__setattr__(self, "model", model)
        with np.load(data / "traj.npz") as ref:
            for key in ("object_pose_ref", "wrist_pose_ref"):
                self.register_buffer(key, torch.as_tensor(ref[key], dtype=torch.float32), persistent=False)
        with np.load(dual / "human_crops.npz") as source:
            crops = torch.from_numpy(source["crops"])
        if crops.shape != (341, 8, IMAGE, IMAGE, 3):
            raise ValueError(crops.shape)
        with torch.no_grad():
            bank = torch.cat([self.tokens(c.to(device).flatten(0, 1).permute(0, 3, 1, 2).float()).half()
                              for c in crops.split(16)])
            if not bank.isfinite().all():
                raise RuntimeError("Nonfinite human feature bank")
        self.register_buffer("human", bank.view(341, 8, CELLS, CH), persistent=False)
        self.goal, self.robot = GridLatent(), GridLatent()
        self.compare = head(3 * 64 + 28, 64)
        self.readout = nn.ModuleDict({"relative": head(64 + 14, LABEL), "delta": head(64, 6)})
        self.net = nn.Sequential(nn.Linear(NUMERIC + 5 * 64, 512), nn.LayerNorm(512), nn.SiLU(),
                                 nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 52))
        with torch.no_grad():
            self.net[-1].weight.mul_(.1)
            self.net[-1].bias.zero_()
        self.augment = False
        self.ablation = self.frozen = None
        self.aux_terms = self.aux_mask = None
        self.physical_steps = None
        self.physical_history = self.imagined_history = None
        self._targets = None
        self.diagnostics = {}

    def tokens(self, rgb):
        return F.layer_norm(self.model(rgb).float(), (CH,))

    @torch.no_grad()
    def _visual(self, s, index):
        # The crop follows the offline reference. No live object coordinate sets the camera.
        ref = self.object_pose_ref[index]
        wrist = self.wrist_pose_ref[index]
        center = ref[:, :3]
        if self.augment:
            center = center + (torch.rand_like(center) - .5) * .024
        # Bound transient mesh and transformer storage. Motion history is still
        # updated in forward once for the entire, consistently ordered world set.
        robot = ref.new_empty((len(index), FEAT))
        for start in range(0, len(index), VISION_BATCH):
            part = slice(start, start + VISION_BATCH)
            state = SimpleNamespace(finger_q=s.finger_q[part], wrist_pose=s.wrist_pose[part],
                                    object_pose=s.object_pose[part])
            rgb = render(state, center[part])
            if self.augment:
                gain = rgb.new_empty((len(rgb), 3, 1, 1)).uniform_(.93, 1.07)
                light = rgb.new_empty((len(rgb), 1, 1, 1)).uniform_(.85, 1.15)
                rgb = (rgb * gain * light).clamp(0, 255)
            robot[part] = self.tokens(rgb).reshape(len(rgb), FEAT)
        cur = index
        if self.ablation == "zg_shift":
            cur = (index + 50).clamp_max(340)
        elif self.ablation == "zg_fixed":
            cur = torch.zeros_like(index)
        nxt = (cur + 1).clamp_max(340)
        aug = torch.randint(8, index.shape, device=index.device) if self.augment else torch.zeros_like(index)
        now = self.human[cur, aug].float().flatten(1)
        future = self.human[nxt, aug].float().flatten(1)

        self._targets = None
        if self.aux_terms is not None or not self.training:
            actual = s.object_pose
            delta = torch.cat((50. * (ref[:, :3] - actual[:, :3]),
                               orientation_error(actual[:, 3:], ref[:, 3:])), -1)
            self._targets = (relative_labels(ref, wrist), relative_labels(actual, s.wrist_pose), delta)
        return now, future, robot, wrist.flatten(1)

    def encode(self, s, g, h, cursor):
        index = cursor.long().clamp(0, 340)
        # g is the next command target. The comparison uses the current reference wrist.
        numeric = torch.cat((s.finger_q, s.wrist_pose.flatten(1), g.finger_q, g.wrist_pose.flatten(1),
                             .1 * s.finger_qd, .25 * s.wrist_twist.flatten(1), h.previous_action,
                             h.previous_previous_action), 1)
        return torch.cat((numeric, *self._visual(s, index), index[:, None].float()), 1)

    def _robot_motion(self, tokens, zr, index):
        # Cache frozen tokens, so both timesteps use the same current trainable projection.
        imagining = self.aux_terms is not None
        if imagining:
            prev = self.imagined_history if self.aux_terms else None
            self.imagined_history = (tokens.clone(), index)
        else:
            prev = self.physical_history
            self.physical_history = (tokens.clone(), index)
        if prev is None or prev[0].shape != tokens.shape:
            return torch.zeros_like(zr)
        previous, cursor = prev
        continuous = index == cursor + 1
        if not imagining and self.physical_steps is not None:
            continuous &= self.physical_steps() > 0
        return torch.where(continuous[:, None], zr - self.robot(previous), 0.)

    def forward(self, x):
        numeric = x[:, :NUMERIC]
        # The numeric slice stays differentiable through the imagined dynamics.
        now, future, robot, wg, cursor = x[:, NUMERIC:].detach().split((FEAT, FEAT, FEAT, 14, 1), 1)
        index = cursor[:, 0].long()
        wr = numeric[:, 40:54].detach()
        zg = self.goal(now.reshape(-1, CELLS, CH))
        dzg = self.goal(future.reshape(-1, CELLS, CH)) - zg
        tokens = robot.reshape(-1, CELLS, CH)
        zr = self.robot(tokens)
        if self.ablation == "zr_zero":
            zr = torch.zeros_like(zr)
        elif self.ablation == "zr_freeze":
            if self.frozen is None:
                self.frozen = zr.detach().clone()
            zr = self.frozen
        if self.ablation in ("zr_zero", "zr_freeze"):
            dzr = torch.zeros_like(zr)
            self.physical_history = None
        else:
            dzr = self._robot_motion(tokens, zr, index)
        joint = self.compare(torch.cat((zg, zr, zg * zr, wg, wr), 1))
        action = self.net(torch.cat((numeric.clamp(-6., 6.), zg, zr, dzg, dzr, joint), 1)).tanh()
        if self._targets is not None:
            self._supervise(zg, zr, joint, wg, wr, index)
            self._targets = None
        return action

    def _supervise(self, zg, zr, joint, wg, wr, index):
        goal = self.readout["relative"](torch.cat((zg, wg), 1))
        robot = self.readout["relative"](torch.cat((zr, wr), 1))
        delta = self.readout["delta"](joint)
        if self.aux_terms is not None:
            keep = self.aux_mask & ~held_out(index)
            terms = torch.stack([(pred - target).square().mean(1)
                                 for pred, target in zip((goal, robot, delta), self._targets, strict=True)], 1)
            self.aux_terms.append((torch.where(keep[:, None], terms, 0.).sum(0), keep.sum()))
        if not self.training:
            with torch.no_grad():
                self.diagnostics = {}
                for name, pred, target in zip(("goal", "robot"), (goal, robot), self._targets[:2], strict=True):
                    mm, deg = readout_errors(pred, target)
                    for side, i in (("left", 0), ("right", 1)):
                        self.diagnostics[f"{name}_{side}_mm"] = mm[:, i]
                        self.diagnostics[f"{name}_{side}_deg"] = deg[:, i]
                err = delta - self._targets[2]
                self.diagnostics["delta_mm"] = err[:, :3].norm(dim=1) * 20.
                self.diagnostics["delta_rotvec_deg"] = torch.rad2deg(err[:, 3:].norm(dim=1))

    def aux_loss(self):
        """Pool numerator and count across all eligible live intervals before weighting."""
        if not self.aux_terms:
            return None
        sums, counts = zip(*self.aux_terms)
        means = torch.stack(sums).sum(0) / torch.stack(counts).sum().clamp_min(1)
        return means * means.new_tensor((self.single_weight, self.single_weight, 1.))
