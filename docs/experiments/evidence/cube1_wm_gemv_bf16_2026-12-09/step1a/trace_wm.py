"""Profile eager, compiled, and captured Cube1 updates on one fixed r10 Replay batch."""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import linecache
import os
from pathlib import Path
from statistics import mean, median, quantiles
import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils._python_dispatch import TorchDispatchMode

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import cpu_tree

OUT = Path(os.environ["DEXGYM_GEMV_OUTPUT"])
PROFILE_WRAPPER = Path(os.environ["DEXGYM_GEMV_PROFILE_WRAPPER"])
MAT_ATEN = {"aten::bmm", "aten::mm", "aten::matmul", "aten::addmm", "aten::mv", "aten::addmv"}
MAT_EXTERN = {"bmm", "mm", "addmm", "matmul", "mv", "baddbmm", "_mm_plus_mm"}


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def shapes(args):
    return tuple(tuple(x.shape) for x in args if isinstance(x, torch.Tensor))


def read_source_sites(sites):
    return {name: dict(source=linecache.getline(file, line).strip(), file=file, line=line)
            for name, (file, line) in sorted(sites.items())}


class EagerMatSites(TorchDispatchMode):
    def __init__(self):
        self.sites = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        name = func._schema.name
        if name not in MAT_ATEN:
            return func(*args, **kwargs)
        parent = sys._getframe(1)
        while parent and "/source/dexgym/" not in parent.f_code.co_filename:
            parent = parent.f_back
        if parent:
            path, line = parent.f_code.co_filename, parent.f_lineno
            label = f"wm_eager_site|{name}|{path}:{line}|{shapes(args)}"
            self.sites[label] = (path, line)
            with record_function(label):
                return func(*args, **kwargs)
        return func(*args, **kwargs)


class CompiledMatSites:
    def __init__(self, original, sites):
        self.original = original
        self.sites = sites

    def __getattr__(self, name):
        function = getattr(self.original, name)
        if name not in MAT_EXTERN:
            return function

        def annotated(*args, **kwargs):
            parent = sys._getframe(1)
            path, line = parent.f_code.co_filename, parent.f_lineno
            label = f"wm_compiled_site|{name}|{path}:{line}|{shapes(args)}"
            self.sites[label] = (path, line)
            with record_function(label):
                return function(*args, **kwargs)
        return annotated


@contextmanager
def annotate_compiled():
    from torch._inductor.codecache import PyCodeCache

    sites = {}
    original = {}
    for module in PyCodeCache.modules:
        old = getattr(module, "extern_kernels", None)
        if old is not None and module not in original:
            original[module] = old
            module.extern_kernels = CompiledMatSites(old, sites)
    print("annotated generated modules", len(original), flush=True)
    try:
        yield sites
    finally:
        for module, old in original.items():
            module.extern_kernels = old


def trace(name, compute, update, *, cpu=True, record_info=True):
    activities = [ProfilerActivity.CUDA]
    if cpu:
        activities.append(ProfilerActivity.CPU)
    torch.cuda.synchronize()
    with profile(activities=activities, record_shapes=record_info, with_stack=record_info,
                 experimental_config=torch._C._profiler._ExperimentalConfig(verbose=record_info)) as prof:
        if compute is not None:
            compute()
        update()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(OUT / f"{name}.json"))
    print("saved trace", name, flush=True)


def fixed_profile(args, engine, *rest, **named):
    assert engine.iteration == 22000
    assert engine.cfg.wm_batch == 2048 and engine.cfg.wm_window == 8
    assert engine.cfg.wm_batches == 10 and engine.task.physical.num_envs == 4096
    assert engine.compiled_world_model and engine._wm_update_graph is not None
    assert torch.get_float32_matmul_precision() == "high"

    batch = engine.buffer.sample(engine.cfg.wm_batch, engine.cfg.wm_window)
    graph_inputs = engine._world_model_graph_inputs(batch)
    dump("identity.json", dict(
        iteration=engine.iteration, wm_batch=engine.cfg.wm_batch, window=engine.cfg.wm_window,
        environments=engine.task.physical.num_envs, updates_per_iteration=engine.cfg.wm_batches,
        shapes={name: list(value.shape) for name, value in graph_inputs.items()},
        valid=int(graph_inputs["mask"].sum()), torch_version=torch.__version__,
        device=torch.cuda.get_device_name(), float32_matmul_precision=torch.get_float32_matmul_precision(),
        mode=engine.wm.features.mode, assisted=bool(engine.wm.features.feature_dim == 376),
        bf16=engine.wm.mlp_bf16,
    ))

    parameters = tuple(engine.wm.parameters())
    (optimizer,) = engine.optimizers_for("wm")
    wm_saved = deepcopy(cpu_tree(engine.wm.state_dict()))
    optimizer_saved = deepcopy(cpu_tree(optimizer.state_dict()))

    def reset():
        engine.wm.load_state_dict(wm_saved)
        optimizer.load_state_dict(deepcopy(optimizer_saved))
        for parameter in parameters:
            parameter.grad = None
        torch.cuda.synchronize()

    compiled = engine.world_model_losses
    eager = type(engine).world_model_losses.__get__(engine)

    def compute(loss_fn):
        with record_function("wm_phase_forward"):
            (loss,), _ = loss_fn(graph_inputs)
        with record_function("wm_phase_backward"):
            grads = torch.autograd.grad(loss, parameters)
        with record_function("wm_phase_clip"):
            for parameter, grad in zip(parameters, grads, strict=True):
                parameter.grad = grad
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)

    def step():
        with record_function("wm_phase_adam"):
            optimizer.step()

    if not os.environ.get("DEXGYM_GEMV_SKIP_EAGER"):
        compute(eager)
        eager_sites = EagerMatSites()
        with eager_sites:
            trace("eager", lambda: compute(eager), step)
        dump("eager_sites.json", read_source_sites(eager_sites.sites))
        reset()

    print("warming compiled forward and backward", flush=True)
    compute(compiled)
    with annotate_compiled() as compiled_sites:
        trace("compiled", lambda: compute(compiled), step)
    dump("compiled_sites.json", read_source_sites(compiled_sites))
    reset()

    spec = importlib.util.spec_from_file_location("stage_witness", PROFILE_WRAPPER)
    graph_profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_profile)
    graph = graph_profile.TimedGraph(engine._single_world_model_loss, optimizer, parameters)
    for _ in range(8):
        graph(graph_inputs)
    torch.cuda.synchronize()
    trace("captured", None, lambda: graph(graph_inputs), cpu=False, record_info=False)
    torch.cuda.reset_peak_memory_stats()
    updates = []
    for _ in range(200):
        graph(graph_inputs)
        torch.cuda.current_stream().synchronize()
        updates.append(graph.stage_ms())
    dump("microbenchmark.json", {
        "raw_ms": updates,
        "peak_active_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "stats_ms": {key: dict(mean=mean(row[key] for row in updates),
                               p50=median(row[key] for row in updates),
                               p95=quantiles([row[key] for row in updates], n=100, method="inclusive")[94])
                     for key in updates[0]},
    })
    print("fixed WM attribution finished", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    from torch._inductor import config
    config.trace.enabled = True
    config.trace.debug_dir = str(OUT / "inductor_debug")
    v1g_train.run_iterations = fixed_profile
    v1g_train.main()
