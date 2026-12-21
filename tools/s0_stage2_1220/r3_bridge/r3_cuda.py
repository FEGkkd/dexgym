"""Frozen L4 R3, single-stream FP32 inference. No simulator or transport.

The only inputs are the original 667 features, reference xyz+xyzw, and
measured XYZRGB. One instance owns one recurrent history and one staging area.
"""
import hashlib
import importlib.util
import io
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


SHA = "641d876b479396939d8f6cc70d43c6414572ad4a329473866465ebef2e066b06"
MODEL_SHA = "1e919f600890332d7f05d7907261e8f391ce2e05bf0e3ecf111c4bef43378160"
MODEL = Path.home() / "dexgym/tools/s0_fixed_1219/model.py"


def _load(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("R3 fingerprint")
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("R3 model fingerprint")
    spec = importlib.util.spec_from_file_location("_r3_fixed", MODEL)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    net, ck = model.load_student(io.BytesIO(data), device="cpu")
    if (ck["arch"], ck["round"], ck["level"]) != ("D", 3, "L4"):
        raise ValueError("Expected L4 R3 architecture D")
    return model, net.eval().requires_grad_(False).float()


class _Frame:
    """Static B=T=1 specialization of Student.forward with cur_override."""

    def __init__(self, model, net):
        self.net = net
        dev = net.mean.device
        self.inputs = net.mean.new_zeros(667 + 7 + 1024 * 6)
        self.x = self.inputs[:667].view(1, 667)
        self.goal = self.inputs[667:674].view(1, 7)
        self.goal[0, 6] = 1
        self.pc = self.inputs[674:].view(1, 1024, 6)
        self.state = net.mean.new_zeros(1, 1, net.hidden)
        self.wrist = model.WRIST
        # cell_index and voxelize_pair_s2d normally construct CPU constants
        # on every call. Materialize these and the coord cache before capture.
        self.center = net.mean.new_tensor(model.C_A)
        self.dims = net.mean.new_tensor(model.GRID)
        self.half = self.dims / 2
        self.last = (self.dims - 1).long()
        self.cell = model.CELL
        self.coords = model.coord_s2d(dev, torch.float32)

    def _vision(self):
        # Only the supplied reference drives template.target. There is no
        # call to template.current or input for a measured object pose.
        pts = torch.cat((self.pc, self.net.template.target(self.goal)), 1)
        u = (pts[..., :3] - self.center) / self.cell + self.half
        idx = u.floor()
        inside = ((idx >= 0) & (idx < self.dims)).all(-1)
        idx = torch.minimum(idx.long().clamp_min(0), self.last)
        bx, by, bz = (idx // 2).unbind(-1)
        sx, sy, sz = (idx % 2).unbind(-1)
        flat = (((bx * 12 + by) * 16 + bz) * 8 + (sx * 4 + sy * 2 + sz))[0]
        feat = torch.cat((torch.ones_like(u[..., :1]), u - idx - .5, pts[..., 3:]), -1)
        feat = (feat * inside[..., None])[0]
        v = pts.new_zeros(40 * 24 * 32, 2, 7)
        v[:, 0].index_add_(0, flat[:1024], feat[:1024])
        v[:, 1].index_add_(0, flat[1024:], feat[1024:])
        v[..., 1:] /= v[..., :1].clamp_min(1)
        v[..., :1] /= 4
        v = v.view(1, 20, 12, 16, 8, 14)

        # Student._enc_chunk forces BF16 on CUDA. Reuse its exact modules
        # without the cast, with identical subcell order and OR pooling.
        vis = self.net.vis
        x = torch.cat((v, self.coords.unsqueeze(0)), -1)
        h = vis.body[0].s2d(x.flatten(-2))
        for layer in vis.body[1:]:
            h = layer(h)
        mask = (v[..., 0::7] > 0).any(4).permute(0, 4, 1, 2, 3).float()
        mask = F.max_pool3d(F.max_pool3d(mask, 2, 2), 2, 2)
        return vis.readout(h.permute(0, 4, 1, 2, 3), mask)

    def __call__(self):
        net = self.net
        xn = (self.x - net.mean) / net.std
        pre = net.enc(xn)
        f = net.fuse(torch.cat((self._vision(), F.elu(pre)), -1))
        inp = torch.cat((f, net.wrist(xn[..., self.wrist])), -1)
        # One-layer PyTorch GRU (r,z,n), no dynamic cuDNN RNN workspace.
        g = net.gru
        prev = self.state[0]
        ir, iz, inn = F.linear(inp, g.weight_ih_l0, g.bias_ih_l0).chunk(3, -1)
        hr, hz, hn = F.linear(prev, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
        n = torch.tanh(inn + torch.sigmoid(ir + hr) * hn)
        h = n + torch.sigmoid(iz + hz) * (prev - n)
        action = torch.tanh(net.head(pre + net.proj(torch.cat((h, f), -1))))
        prev.copy_(h)  # captured in the graph, stable address across replays
        return torch.where(torch.isfinite(h).all(), action, torch.nan)


class CudaDeploy:
    """Synchronous CPU boundary. Capture failures propagate, never fall back."""

    @torch.inference_mode()
    def __init__(self, path, graph=True):
        model, net = _load(path)
        if not torch.cuda.is_available():
            raise RuntimeError("R3 requires CUDA for this backend")
        self.backend = "cuda_graph" if graph else "cuda_eager"
        # Process-wide settings in the isolated inference worker.
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._stream = torch.cuda.Stream()
        self._graph = None
        with torch.cuda.stream(self._stream), torch.autocast("cuda", enabled=False):
            self.net = net.cuda()
            frame = self._frame = _Frame(model, self.net)
            self._host = torch.empty_like(frame.inputs, device="cpu", pin_memory=True)
            self._buf = self._host.numpy()
            for _ in range(4):
                out = frame()
            self._out = torch.empty_like(out, device="cpu", pin_memory=True)
            self._stream.synchronize()
            if graph:
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=self._stream):
                    self._action = frame()
                self._graph.replay()
            frame.state.zero_()
            self._stream.synchronize()
        self.reset()

    def reset(self):
        # Core.reset also sets .h directly. Clear on the inference stream
        # before the next frame so both reset paths have identical semantics.
        self.h = None

    @torch.inference_mode()
    def step(self, x, target, cloud):
        for value, size in ((x, 667), (target, 7)):
            if (not isinstance(value, torch.Tensor) or value.shape != (1, size)
                    or value.dtype != torch.float32 or value.device.type != "cpu"):
                raise ValueError(f"Expected CPU float32 [1,{size}]")
        if (not isinstance(cloud, np.ndarray) or cloud.shape != (1024, 6)
                or cloud.dtype != np.float32):
            raise ValueError("Expected float32 XYZRGB [1024,6]")
        self._buf[:667] = x.detach().numpy()[0]
        self._buf[667:674] = target.detach().numpy()[0]
        self._buf[674:].reshape(1024, 6)[:] = cloud
        if not np.isfinite(self._buf).all():
            raise ValueError("Non-finite R3 input")
        frame = self._frame
        with torch.cuda.stream(self._stream):
            if self.h is None:
                frame.state.zero_()
            frame.inputs.copy_(self._host, non_blocking=True)
            if self._graph is None:
                with torch.autocast("cuda", enabled=False):
                    action = frame()
            else:
                self._graph.replay()
                action = self._action
            if action.shape != (1, 52) or action.dtype != torch.float32:
                raise RuntimeError("Unexpected R3 output")
            self._out.copy_(action)  # blocking D2H before reusing pinned inputs
        result = self._out.clone()
        self.h = frame.state
        a = result.numpy()
        if not np.isfinite(a).all() or np.abs(a).max() > 1.000001:
            self.reset()
            raise FloatingPointError("Invalid R3 action or recurrent state")
        return result
