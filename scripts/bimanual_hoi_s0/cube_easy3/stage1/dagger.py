"""Stage 1 distillation of a candidate-3 Teacher into the fixed-grid point-cloud Student (arch D), by DAgger on GPU.

One process: Warp worlds of the Teacher's own training environment (friction 0.20-0.40, mass and finger spread, arm model,
late commands, right-arm error, pushes, twists, hits, hand-placed starts, displaced starts) are stepped by the Teacher
(round 0) or a per-control Teacher/Student mix; the Teacher labels every visited state from the exact object state, the
Student sees clouds. In half of the episodes its cube cloud is 2-8 controls late, as a camera would be.
Round 0 clones the Teacher, later rounds add data and continue training on everything.
usage (training machine, through run.sh): dagger.py --teacher T.actor.pt --out DIR [--rounds 9 ...]; resumes from DIR/rNN.pt.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from model import KEEP, CloudTemplate, Student, build_template, hand_geoms  # noqa: E402

DEV = torch.device("cuda:0")
FIELDS = ("x", "geo", "cube", "goal", "label")


def make_env(scene, action, worlds, seed):
    from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
    from dexgym.tasks.direct.bimanual_hoi_s0.env import EnvConfig, TrackingEnv
    from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, TERMINATION_CONFIG
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import CONSTRAINTS_PER_WORLD, CONTACTS_PER_WORLD
    _, model, ref, starts = scene
    starts = np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64)
    env = TrackingEnv(EnvConfig(num_envs=worlds, device="cuda:0", horizon=ref.control_intervals, seed=seed, action=action,
                                full_reference_episode=True, contacts_per_world=CONTACTS_PER_WORLD,
                                constraints_per_world=CONSTRAINTS_PER_WORLD, reward=REWARD_CONFIG,
                                termination=replace(TERMINATION_CONFIG, rotation_rad=float(np.radians(60)))),
                      reference=ref, model=deepcopy(model), qualified_frames=starts)
    env.config = replace(env.config, horizon=10 ** 6)  # episodes end at the end of the clip, never by the clock
    env.perception = Perception()
    env.perception.scale = env.perception.arm_scale = 1.  # disturbances and arm at full strength; the pose itself is exact
    env.domain = DomainRandomization()
    env.object_kicks, env.static_starts = (.015, .25, 4.), .5
    env.reset_object_noise = (.012, np.radians(20.), .5)
    whole = env._perturbed_object_pose

    def noise(pose, size=None, frames=None):  # the first frame gets the Teacher's smaller start error
        return torch.where((frames == 0)[:, None], whole(pose, (.004, np.radians(3.), .8), frames), whole(pose, size, frames))
    env._perturbed_object_pose = noise
    return env


class Collector:
    def __init__(self, env, teacher, args):
        self.env, self.teacher, self.n, self.args = env, teacher, env.num_envs, args
        self.ids = torch.as_tensor(hand_geoms(env.model), device=DEV)
        self.keep = torch.as_tensor(KEEP, device=DEV)
        self.gen = torch.Generator(device=DEV).manual_seed(args.seed + 1)
        self.failures = torch.zeros(0, dtype=torch.long, device=DEV)

    def begin(self, round_, hidden):
        """All worlds start new episodes: 45% at the first frame, 30% shortly before last round's failures, else anywhere."""
        zeros = torch.zeros(4500, dtype=torch.long, device=DEV)
        if len(self.failures) > 50:
            pick = self.failures[torch.randint(len(self.failures), (3000,), generator=self.gen, device=DEV)]
            back = torch.randint(15, 60, (3000,), generator=self.gen, device=DEV)
            self.env.reset_focus = (torch.cat((zeros, (pick - back).clamp_min(0))), .75)
        else:
            self.env.reset_focus = (zeros, .45)
        self.obs = self.env.reset()
        self.h = torch.zeros(1, self.n, hidden, device=DEV)
        self.ring = self.env._state.object_pose[None].repeat(9, 1, 1)
        self.fresh = torch.ones(self.n, dtype=torch.bool, device=DEV)
        self.late = self._late()
        self.first = self.env.progress.cursor == 0

    def _late(self):
        r = lambda: torch.rand(self.n, generator=self.gen, device=DEV)
        return torch.where(r() < .5, 2 + (r() * 7).long().clamp_max(6), 0)

    @torch.inference_mode()
    def run(self, student, beta, steps):
        import warp as wp
        from dexgym.tasks.direct.bimanual_hoi_s0.mdp import held, next_goal_index
        env, worlds = self.env, torch.arange(self.n, device=DEV)
        rows = {k: [] for k in FIELDS + ("fresh",)}
        count = dict(ended=0, failed=0, dropped=0, first_done=0, first_failed=0)
        failures, mse = [], 0.
        for _ in range(steps):
            x817 = self.teacher.simulation_input(self.obs)
            label = self.teacher(x817)
            d = env.batch.data
            geo = torch.cat((wp.to_torch(d.geom_xpos)[:, self.ids], wp.to_torch(d.geom_xmat)[:, self.ids].flatten(-2)), -1)
            goal = env._goal(next_goal_index(env.progress, env.limit(env.progress.cursor)), held(env.progress)).object_pose
            cube, x = self.ring[self.late, worlds], x817[:, self.keep]
            action = label
            if beta < 1:
                self.h[:, self.fresh] = 0.
                a, h = student(x[:, None], geo[:, None], cube[:, None], goal[:, None], self.h)
                a, self.h = a[:, 0].float(), h.float()
                mse += float(((a - label) ** 2).mean())
                action = torch.where((torch.rand(self.n, generator=self.gen, device=DEV) < beta)[:, None], label, a)
            for k, v in zip(FIELDS + ("fresh",), (x, geo, cube, goal, label, self.fresh)):
                rows[k].append(v.clone())
            out = env.step(action)
            self.obs = out.observation
            t = out.transition
            bad, done = t.failure, t.done
            failures.append(t.progress.cursor[bad])
            for k, v in (("ended", done & ~bad), ("failed", bad), ("dropped", bad & out.dropped),
                         ("first_done", done & ~bad & self.first), ("first_failed", bad & self.first)):
                count[k] += int(v.sum())
            now = env._state.object_pose
            self.ring = torch.where(done[None, :, None], now[None], torch.cat((now[None], self.ring[:-1])))
            self.late = torch.where(done, self._late(), self.late)
            self.first = torch.where(done, env.progress.cursor == 0, self.first)
            self.fresh = done
        self.failures = torch.cat(failures)
        hist = torch.histc(self.failures.float(), 16, 0, 800).long().tolist()
        return {k: torch.stack(v, 1).clone() for k, v in rows.items()}, dict(count, student_mse=mse / steps, failures_per_50_frames=hist)


class Data:
    """All rounds on the GPU, every row kept. A segment is one episode's part inside one round."""

    def __init__(self):
        self.parts, self.n, self.rounds = [], 0, []

    def add(self, r):
        n, t = r["fresh"].shape
        i = torch.arange(n * t, device=DEV).view(n, t)
        cut = r["fresh"].clone()
        cut[:, 0] = True
        first = torch.where(cut, i, 0).cummax(1).values
        last = torch.cat((torch.where(cut, i, n * t)[:, 1:], i[:, -1:] + 1), 1).flip(1).cummin(1).values.flip(1)
        self.parts.append({k: r[k].flatten(0, 1).to(DEV) for k in FIELDS} | dict(
            first=(first + self.n).flatten(), last=(last + self.n).flatten(), opens=r["fresh"].flatten().to(DEV)))
        self.n += n * t
        self.t = {k: torch.cat([p[k] for p in self.parts]) for k in self.parts[0]}
        self.parts = [self.t]

    def batch(self, size, length, burn, gen):
        i = torch.randint(self.n, (size,), device=DEV, generator=gen)
        first, last = self.t["first"][i], self.t["last"][i]
        i = torch.where(torch.rand(size, device=DEV, generator=gen) < .15, first, i)
        s = torch.minimum(i, torch.maximum(first, last - length))
        t = torch.arange(length, device=DEV)
        idx = s[:, None] + t
        valid = idx < last[:, None]
        idx = torch.minimum(idx, last[:, None] - 1)
        # the loss skips the first `burn` rows, except where the window opens a real episode (the memory is zero there)
        return {k: self.t[k][idx] for k in FIELDS}, valid & ((t >= burn)[None] | self.t["opens"][s][:, None])


def train(student, opt, data, steps, args, seed, log):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    student.train()
    began, run = time.time(), None
    for it in range(steps):
        f = min(1., (it + 1) / 200) * (.5 * (1 + np.cos(np.pi * it / steps)) * .9 + .1)
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        b, mask = data.batch(args.batch, args.window, args.burn, gen)
        a, _ = student(b["x"], b["geo"], b["cube"], b["goal"], aug=True, gen=gen)
        loss = (((a - b["label"]) ** 2).mean(-1) * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        opt.step()
        if it % 50 == 0 or it == steps - 1:
            v = loss.item()
            run = v if run is None else .8 * run + .2 * v
        if (it + 1) % 500 == 0:
            log(f"  train {it + 1}/{steps} loss {run:.6f} {(time.time() - began) / (it + 1):.3f} s/step")
    student.eval()
    return run


def main():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--control-steps", type=int, default=300)  # per world and round; x1024 worlds = 307k rows
    p.add_argument("--steps", type=int, nargs="+", default=[5000, 2000, 2000, 2000, 3000])  # the last value repeats
    p.add_argument("--batch", type=int, default=416)
    p.add_argument("--window", type=int, default=24)
    p.add_argument("--burn", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--check", action="store_true", help="only the input and Teacher checks")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def log(*a):
        line = time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, a))
        print(line, flush=True)
        with open(args.out / "log.txt", "a") as f:
            f.write(line + "\n")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    scene = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
    teacher, meta = load_v1g_actor(args.teacher)
    teacher = teacher.to(DEV).eval().requires_grad_(False)
    action = meta["physical_identity"]["action"]
    template = build_template(scene[1])
    torch.manual_seed(args.seed)
    student = Student(CloudTemplate(**template)).from_teacher(teacher).to(DEV).channels_last()
    opt = torch.optim.AdamW([dict(params=student.new_params(), lr=args.lr, weight_decay=1e-4, base=args.lr),
                             dict(params=student.teacher_params(), lr=.2 * args.lr, weight_decay=0., base=.2 * args.lr)],
                            betas=(.9, .99))
    done = sorted(int(f.stem[1:]) for f in args.out.glob("r[0-9][0-9].pt"))
    env = make_env(scene, action_scales_for_saved_contract(action), args.worlds, args.seed + 100 * len(done))
    log("ready", json.dumps(dict(vars(args), teacher=str(args.teacher), out=str(args.out))),
        f"parameters {sum(x.numel() for x in student.parameters())} gpu {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")
    col = Collector(env, teacher, args)
    if args.check:
        return check(env, teacher, student, col, log)
    data = Data()
    for r in done:
        data.add(torch.load(args.out / f"data_r{r:02d}.pt", map_location=DEV, mmap=True))
    if done:
        ck = torch.load(args.out / f"r{done[-1]:02d}.pt", map_location=DEV, weights_only=False)
        student.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        col.failures = ck["failures"].to(DEV)
        log("continue after round", done[-1], "rows", data.n)
    student.eval()
    for r in range(len(done), args.rounds):
        beta, began = {0: 1., 1: .5, 2: .25}.get(r, 0.), time.time()
        file = args.out / f"data_r{r:02d}.pt"
        if file.exists():  # collected before a restart
            rows, stats = torch.load(file, map_location=DEV), "from file"
            col.failures = rows.pop("failures", col.failures)
        else:
            col.begin(r, student.hidden)
            rows, stats = col.run(student, beta, args.control_steps)
            torch.save(dict(rows, failures=col.failures), args.out / "tmp.pt")
            os.replace(args.out / "tmp.pt", file)
        data.add(rows)
        del rows
        torch.cuda.empty_cache()
        log(f"round {r}: beta {beta} rows {data.n} in {time.time() - began:.0f} s", json.dumps(stats))
        steps, began = args.steps[min(r, len(args.steps) - 1)], time.time()
        loss = train(student, opt, data, steps, args, args.seed + r, log)
        torch.save(dict(state=student.state_dict(), opt=opt.state_dict(), failures=col.failures.cpu()), args.out / "tmp.pt")
        os.replace(args.out / "tmp.pt", args.out / f"r{r:02d}.pt")
        torch.save(dict(state=student.state_dict(), round=r, template=template, arch="D", init_seed=args.seed, action=action,
                        teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest()), args.out / "tmp.pt")
        os.replace(args.out / "tmp.pt", args.out / f"r{r:02d}.student.pt")
        log(f"round {r} done: loss {loss:.6f} train {time.time() - began:.0f} s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    log("all rounds done")


@torch.inference_mode()
def check(env, teacher, student, col, log):
    """No object state reaches the Student; the untrained Student equals the Teacher with the object columns at their mean;
    the clouds stay inside the fixed grid; the Teacher alone keeps the cube under the collection disturbances."""
    from model import cell_index, GRID
    col.begin(0, student.hidden)
    obs = teacher.simulation_input(col.obs).clone()
    s = env._state
    env._state = replace(s, object_pose=s.object_pose + .01, object_twist=s.object_twist + 1.)
    ring = env.perception_state.clone()
    env.perception_state = env.perception_state + torch.where(torch.arange(ring.shape[1], device=DEV) >= 4, .01, 0.) * (
        torch.arange(ring.shape[1], device=DEV) < 32)
    moved = teacher.simulation_input(env._observation())
    env._state, env.perception_state = s, ring
    changed = ((moved - obs).abs().amax(0) > 1e-7).nonzero().flatten()
    log("columns that move with the cube:", len(changed), "of those seen by the Student:",
        int(torch.isin(changed, col.keep).sum()))
    filled = teacher.norm.mean.expand_as(obs).clone()
    filled[:, col.keep] = obs[:, col.keep]
    z = torch.zeros(col.n, 1, 7, device=DEV)
    z[..., 6] = 1.
    a, _ = student.eval()(obs[:, None][..., col.keep], torch.zeros(col.n, 1, 54, 12, device=DEV), z, z)
    log("untrained Student against the Teacher without object:", float((a[:, 0] - teacher(filled)).abs().max()))
    rows, stats = col.run(student, 1., 200)
    flat = {k: rows[k][:, ::20].flatten(0, 1) for k in ("geo", "cube", "goal")}
    pts = student.template.current(flat["geo"], flat["cube"])
    u = cell_index(pts[..., :3])
    out = ((u < 0) | (u >= torch.tensor(GRID, device=DEV))).any(-1)
    log("points outside the grid: hands", float(out[:, :768].float().mean()), "cube", float(out[:, 768:].float().mean()))
    log("Teacher alone, 200 controls:", json.dumps(stats), f"gpu {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")


if __name__ == "__main__":
    main()
