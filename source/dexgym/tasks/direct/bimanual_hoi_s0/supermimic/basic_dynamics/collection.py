"""Collect compact, split-isolated, measured 50 Hz Warp transitions for dynamics fitting."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch


SPLITS = ("train", "development", "qualification")
BEHAVIORS = ("ppo6000", "perturbed_ppo6000", "structured_pulse", "zero", "bounded_random", "frozen_random_actor")
DISTRIBUTIONS = ("teacher", "exploration", "cold_start")
GROUP = (0, 0, 1, 1, 2, 2)
EVENTS = ("approach", "stable_left", "stable_right", "bilateral", "static_hold", "translation",
          "rotation", "sliding", "recontact", "release", "establishment", "no_contact")
HORIZONS = (1, 2, 4, 8, 16)
DEFAULT_LIBRARY = Path("data/hoi/processed/cube1_1085186d_000165_000543")
DEFAULT_TEACHER = Path("models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt")


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def split_ranges(manifest, reference_sha, states):
    if manifest["reference_sha256"] != reference_sha:
        raise ValueError("Split registration belongs to another reference")
    ranges = {s: [tuple(row) for row in manifest["splits"][s]["reference_ranges"]] for s in SPLITS}
    intervals = sorted((int(lo), int(hi), s) for s, rows in ranges.items() for lo, hi in rows)
    if any(not rows for rows in ranges.values()) or any(not 0 <= lo < hi <= states for lo, hi, _ in intervals):
        raise ValueError("Reference partitions must be nonempty half-open intervals on the actual reference")
    if any(first[1] > second[0] for first, second in zip(intervals, intervals[1:])):
        raise ValueError("Overlapping reference ranges across physical acquisitions")
    return ranges


def inside(cursor, ranges, reserve=0):
    mask = torch.zeros_like(cursor, dtype=torch.bool)
    for lo, hi in ranges:
        mask |= (lo <= cursor) & (cursor + reserve < hi)
    return mask


def episode_prefix(split, run_id):
    if split not in SPLITS or not 0 <= run_id < 2**18:
        raise ValueError("Choose a registered split and a nonnegative run-id below 262144")
    return ((SPLITS.index(split) + 1) << 60) | (run_id << 42)


def windows(data, horizon):
    """Valid per-shard starts. A valid terminal transition may end a prediction window."""
    valid, done, episode, cursor = (data[key] for key in ("valid", "done", "episode_id", "cursor"))
    if horizon < 1:
        raise ValueError("Window length must be positive")
    if horizon > len(valid):
        return valid[:0]
    ok = valid.unfold(0, horizon, 1).all(-1)
    if horizon > 1:
        linked = ~done[:-1] & (episode[1:] == episode[:-1]) & (cursor[1:] == cursor[:-1] + 1)
        ok &= linked.unfold(0, horizon - 1, 1).all(-1)
    return ok


class FrozenBehaviors:
    def __init__(self, lanes, device, seed, fractions, actor_seed=38171):
        from ..exploration import pulse_templates
        self.weights = torch.as_tensor(fractions, device=device, dtype=torch.float32)
        if len(fractions) != 6 or min(fractions) < 0 or abs(sum(fractions) - 1.) > 1e-6:
            raise ValueError("Six frozen behavior fractions must be non-negative and sum to one")
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.kind = torch.zeros(lanes, device=device, dtype=torch.long)
        self.episode = torch.full_like(self.kind, -1)
        self.remaining = torch.zeros_like(self.kind)
        self.pulse = torch.zeros(lanes, 52, device=device)
        self.smooth = torch.zeros_like(self.pulse)
        self.templates = pulse_templates().to(device)
        self.random_weights = None
        if fractions[-1]:
            # Fixed, untrained controller with an independent seed and normalized observation groups.
            rng = torch.Generator(device="cpu").manual_seed(actor_seed)
            self.random_weights = (torch.randn(757, 64, generator=rng).div_(757**.5).to(device),
                                   torch.randn(64, 52, generator=rng).div_(64**.5).to(device))

    def __call__(self, teacher, obs, episode):
        new = self.episode != episode
        size, dev = self.kind.shape, self.kind.device
        choice = torch.multinomial(self.weights, len(self.kind), replacement=True, generator=self.rng)
        self.kind = torch.where(new, choice, self.kind)
        renew = new | (self.remaining <= 0)
        index = torch.randint(len(self.templates), size, device=dev, generator=self.rng)
        sign = 2 * torch.randint(2, size, device=dev, generator=self.rng) - 1
        duration = torch.randint(2, 11, size, device=dev, generator=self.rng)
        self.pulse = torch.where(renew[:, None], self.templates[index] * sign[:, None], self.pulse)
        self.remaining = torch.where(renew, duration, self.remaining) - 1
        noise = torch.randn(self.smooth.shape, device=dev, generator=self.rng)
        self.smooth = torch.where(new[:, None], noise, .9*self.smooth + (1-.9**2)**.5*noise)
        k = self.kind[:, None]
        actions = torch.where(k == 0, teacher, torch.where(k == 1, teacher.clamp(-1, 1) + .22*self.pulse,
                    torch.where(k == 2, .7*self.pulse, torch.where(k == 4, .85*self.smooth.tanh(), 0.))))
        if self.random_weights is not None:
            a, b = self.random_weights
            random_action = .85*((obs.clamp(-8, 8) @ a).tanh() @ b).tanh()
            actions = torch.where(k == 5, random_action, actions)
        self.episode = episode
        return actions


class LastContact:
    """Reuse audited solver-stage reduction once per interval for endpoint contact and tangential slip."""
    def __init__(self, env):
        import warp as wp
        from ..physics_informed import wrench_collection as wc
        self.wp, self.wc, self.b = wp, wc, env.batch
        name = str(env.device)
        layout, model = env.batch.layout, env.model
        self.object = layout.object_body_id
        with env.batch.stream():
            self.objects = wp.array([i in layout.object_geom_ids for i in range(model.ngeom)], dtype=wp.bool, device=name)
            self.geom_body = wp.array(model.geom_bodyid, dtype=wp.int32, device=name)
            self.root = wp.array(model.body_rootid, dtype=wp.int32, device=name)
            self.side = wp.array(layout.hand_side, dtype=wp.int32, device=name)
            self.region = wp.array(layout.hand_region, dtype=wp.int32, device=name)
            self.out = torch.zeros(env.num_envs, wc._WIDTH, device=env.device)
            self.bad = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
            self.out_wp = wp.from_torch(self.out)
            self.bad_wp = wp.from_torch(self.bad)

    def before_substep(self, index):
        pass

    def after_substep(self, index, **kwargs):
        if index != 9:
            return
        b = self.b
        self.out.zero_()
        self.bad.zero_()
        d, c = b.data, b.data.contact
        self.wp.launch(self.wc._sum_object_wrenches, dim=c.dist.shape[0], stream=b._stream,
                       inputs=[d.nacon, c.worldid, c.geom, c.pos, c.frame, c.dist, c.efc_address, b._force,
                               d.xipos, d.cvel, d.subtree_com, self.object, self.objects, self.geom_body,
                               self.root, self.side, self.region, self.wc.CONTACT_MAX_DISTANCE_M],
                       outputs=[self.out_wp, self.bad_wp])

    def read(self):
        active = self.out[:, self.wc._NORMAL_LOAD:self.wc._DIRECT_TORQUE].unflatten(-1, (2, 6)) > .05
        hands = active.any(-1)
        mode = hands[:, 0].byte() | (hands[:, 1].byte() << 1)
        tangent = self.out[:, self.wc._TANGENT_SPEED:].unflatten(-1, (2, 6))
        speed = torch.where(active, tangent, 0.).amax(dim=(-1, -2))
        return mode, speed, self.bad == 0


def rotation_error(state):
    wrist = state[..., 86:104].unflatten(-1, (2, 3, 3))
    obj = state[..., 119:128].unflatten(-1, (1, 3, 3))
    rot = torch.cat((wrist, obj), -3)
    closure = (rot.transpose(-1, -2) @ rot - torch.eye(3, device=rot.device)).abs().amax(dim=(-1, -2, -3))
    # det via dot/cross avoids a general CPU/GPU factorization.
    a, b, c = rot.unbind(-2)
    det = ((torch.linalg.cross(a, b) * c).sum(-1) - 1.).abs().amax(-1)
    return torch.maximum(closure, det)


def _packed_flags(flags):
    result = torch.zeros_like(flags[0], dtype=torch.int16)
    for bit, value in enumerate(flags):
        result |= value.to(torch.int16) << bit
    return result


def contact_labels(x1, distance_before, distance_after, fraction, previous, endpoint, slip, previous_known, seen_before):
    hand = fraction.unflatten(-1, (2, 6)).amax(-1)
    any_hand = hand > 0
    mode = any_hand[:, 0].byte() | (any_hand[:, 1].byte() << 1)
    linear = torch.linalg.vector_norm(x1[..., 128:131], dim=-1)
    angular = torch.linalg.vector_norm(x1[..., 131:134], dim=-1)
    acquired = previous_known & (previous == 0) & (endpoint != 0)
    released = previous_known & ((previous & ~endpoint) != 0)
    flags = ((mode == 0) & (distance_after < .025) & (distance_after < distance_before-.0002),
             (hand[:, 0] >= .8) & ~any_hand[:, 1], (hand[:, 1] >= .8) & ~any_hand[:, 0], mode == 3,
             (endpoint != 0) & (linear < .05) & (angular < 1.), linear > .05, angular > 1.,
             (endpoint != 0) & (slip > .01), acquired & seen_before, released, acquired, mode == 0)
    return mode, _packed_flags(flags)


def audit_shard(data, previous=None):
    """Audit independently from persisted inputs, including the predecessor across a shard boundary."""
    valid = data["valid"]
    x, x1, u, aux = (data[k] for k in ("x", "x1", "u", "aux"))
    finite = (torch.isfinite(x).all(-1) & torch.isfinite(x1).all(-1) & torch.isfinite(u).all(-1)
              & torch.isfinite(aux).all(-1) & torch.isfinite(data["sim"]).all(-1))
    if bool((valid & ~finite).any()):
        raise ValueError("A valid solver transition contains a nonfinite state, context or issued command")
    eligible_commands = (data["physical_substeps"] == 10) & ~data["numerical_failure"] & ~data["overflow"]
    limits = data["issued_max_error"][eligible_commands]
    if not torch.isfinite(limits).all():
        raise ValueError("Nonfinite issued-command discrepancy on a completed solve")
    rot = torch.maximum(rotation_error(x[valid]), rotation_error(x1[valid]))
    pos_error = float(rot.max()) if len(rot) else 0.
    issue_error = float(limits.max()) if limits.numel() else 0.
    if pos_error > 2e-4 or issue_error > 2e-5:
        raise ValueError(f"Invalid rotation or issued-command mismatch {pos_error:g}, {issue_error:g}")
    count = lambda mask: int(mask.sum())
    if not torch.all(data["next_cursor"] == data["cursor"] + 1):
        raise ValueError("Control k must lead to the next reference index")
    clock_ok = torch.isfinite(data["elapsed_s"]) & ((data["elapsed_s"]-.02).abs() <= 2e-5)
    if bool((valid & (~eligible_commands | ~clock_ok)).any()):
        raise ValueError("Solver clock is inconsistent with the declared valid masks")
    # Prepending one prior row checks links of the exact on-disk data.
    def with_previous(key):
        rows = data[key]
        return torch.cat((previous[key][None], rows)) if previous is not None else rows
    episode, done, cursor = map(with_previous, ("episode_id","done","cursor"))
    ep_change = episode[1:] != episode[:-1]
    if not torch.equal(ep_change, done[:-1]):
        raise ValueError("Unannounced reset or missing episode boundary")
    linked = ~done[:-1]
    vv = with_previous("valid")
    physical = linked & vv[:-1] & vv[1:]
    if not torch.equal((cursor[1:]-cursor[:-1])[linked], torch.ones_like(cursor[1:][linked])):
        raise ValueError("Reference cursor jumped inside a physical episode")
    dx = (with_previous("x1")[:-1] - with_previous("x")[1:]).abs().amax(-1)
    da = (with_previous("u")[:-1, :, 40:] - with_previous("aux")[1:]).abs().amax(-1)
    max_x = float(dx[physical].max()) if physical.any() else 0.
    max_a = float(da[physical].max()) if physical.any() else 0.
    if max_x > 1e-5 or max_a > 2e-5:
        raise ValueError(f"Unaligned next state or previous wrist command {max_x:g}, {max_a:g}")
    return dict(valid=count(valid), terminal_valid=count(valid & data["done"]), complete=count(data["physical_substeps"] == 10),
                solver_substeps=int(data["physical_substeps"].int().sum()), max_rotation_error=pos_error,
                max_issued_error=issue_error, max_contiguous_state_error=max_x, max_previous_command_error=max_a,
                by_behavior=[count(valid & (data["behavior"]==i)) for i in range(6)],
                by_distribution=[count(valid & (data["distribution"]==i)) for i in range(3)],
                by_contact_mode=[count(valid & (data["contact_mode"]==i)) for i in range(4)],
                by_event=[count(valid & ((data["contact_events"].int() & (1 << i)) != 0)) for i in range(len(EVENTS))],
                failures={k:count(data[k]) for k in ("numerical_failure","overflow","task_failure","command_infeasible","split_boundary","dropped")},
                in_shard_windows={str(h):count(windows(data,h)) for h in HORIZONS})


def _sparse_fk(env, geometry):
    state = env._state
    take = slice(0, min(8, env.num_envs))
    points, distance = geometry(state.finger_q[take], state.wrist_pose[take], state.object_pose[take])
    error = float((points-state.hand_points[take]).abs().max())
    if not torch.isfinite(torch.tensor(error)) or error > 2e-5:
        raise ValueError(f"Compiled FK and measured solver landmarks disagree: {error} m")
    return error


def _max_or_zero(values, key):
    return max((row[key] for row in values), default=0.)


def summarize(rows):
    summary = {k:sum(x[k] for x in rows) for k in ("valid","terminal_valid","complete","solver_substeps")}
    for name in ("max_rotation_error","max_issued_error","max_contiguous_state_error","max_previous_command_error"):
        summary[name] = _max_or_zero(rows,name)
    for name in ("by_behavior","by_distribution","by_contact_mode","by_event"):
        summary[name] = [sum(values) for values in zip(*(r[name] for r in rows))]
    for name in ("failures","in_shard_windows"):
        summary[name] = {k:sum(r[name][k] for r in rows) for k in rows[0][name]}
    return summary


def verify_datasets(directories):
    """Re-open sealed shards, verify checksums, chronological links and inter-run lineage namespaces."""
    reports = []
    identities = set()
    contract = None
    for directory in directories:
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf8'))
        if manifest['status'] != 'PASS':
            raise ValueError(f'Unsealed acquisition: {directory}')
        declared = manifest['split_ranges']
        reference_states = manifest.get('source_reference_states', max(hi for group in declared.values() for _, hi in group))
        registered = {'reference_sha256': manifest['reference_sha256'],
                      'splits': {name: {'reference_ranges': value} for name, value in declared.items()}}
        split_ranges(registered, manifest['reference_sha256'], reference_states)
        if manifest['reference_ranges'] != declared[manifest['split']]:
            raise ValueError('Captured range differs from the registered reference partition')
        common = (manifest['reference_sha256'], manifest['scene_sha256'], manifest['teacher_sha256'],
                  manifest['split_manifest_sha256'], declared)
        if contract is not None and contract != common:
            raise ValueError('Dataset runs do not share the same scene, reference, teacher, and split contract')
        contract = common
        namespace = episode_prefix(manifest['split'], manifest['run_id'])
        if namespace in identities or namespace != manifest['episode_prefix']:
            raise ValueError('Duplicate or incorrect physical episode namespace')
        identities.add(namespace)
        if file_sha(directory / manifest['audit']) != manifest['audit_sha256']:
            raise ValueError('Collection audit digest differs from its sealed manifest')
        previous, count, verified = None, 0, []
        for entry in manifest['shards']:
            path = directory / entry['file']
            if file_sha(path) != entry['sha256']:
                raise ValueError(f'Shard SHA-256 mismatch: {path}')
            obj = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
            d = obj['data']
            if (obj['split'] != manifest['split'] or obj['run_id'] != manifest['run_id'] or
                    obj['first_tick'] != count or entry['first_tick'] != count or
                    d['valid'].shape != (entry['steps'],manifest['num_envs'])):
                raise ValueError('Shard order, dimensions, or split provenance are inconsistent')
            lanes = torch.arange(manifest['num_envs'])
            ids = d['episode_id'] - namespace
            if (ids < 0).any() or (ids >= 2**42).any() or not (ids.remainder(len(lanes)) == lanes).all():
                raise ValueError('Shard stores an episode ID outside the registered physical lane namespace')
            if not inside(d['cursor'],manifest['reference_ranges'],reserve=1).all():
                raise ValueError('Shard contains a source or endpoint outside the selected reference partition')
            result = audit_shard(d,previous)
            if result['valid'] != entry['valid']:
                raise ValueError('Recounted valid transitions differ from the registered shard count')
            verified.append(result)
            previous = {k:d[k][-1].clone() for k in ('episode_id','cursor','done','valid','x','x1','u','aux')}
            count += entry['steps']
        total = summarize(verified)
        if count != manifest['controls_requested_per_lane'] or total['valid'] != manifest['valid_transitions']:
            raise ValueError('Incomplete or duplicate physical controls in this sealed run')
        reports.append(dict(directory=str(directory),split=manifest['split'],run_id=manifest['run_id'],
                            manifest_sha256=file_sha(directory / 'manifest.json'),shards=len(verified),**total))
    return dict(status='PASS',runs=reports,checked_unique_namespaces=len(identities),
                valid_transitions=sum(row['valid'] for row in reports))


@torch.inference_mode()
def collect(args):
    from ..codec import StateCodec
    from ..config import load_teacher, make_physical_env, PPO6000_SHA256
    from ..contact_repair import open_scene
    from ..geometry import HandObjectGeometry
    from ..replay import PhysicalReplayEnv
    from ..task_adapter import previous_wrist_context, physics_context, ExactPPOActor
    from ..train import module_hash
    from ...mdp import OBSERVATION_GROUPS
    from ...assets.build_assets import _assemble
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("The physical dataset requires actual MuJoCo Warp CUDA simulation")
    if args.num_envs < 1 or args.shard_steps < 1 or args.controls < 1 or args.controls*args.num_envs >= 2**42:
        raise ValueError("Each run must have positive, bounded dimensions")
    prefix = episode_prefix(args.split,args.run_id)
    registration = json.loads(args.split_manifest.read_text(encoding="utf8"))
    args.library = args.library.parent if args.library.is_file() else args.library
    asset, model, ref, starts = open_scene(args)
    ranges = split_ranges(registration, ref.sha256, ref.num_states)
    seed = args.seed + args.run_id*31 + SPLITS.index(args.split)*100003
    physical = make_physical_env(model, ref, starts, num_envs=args.num_envs, device=args.device, seed=seed)
    ranges_here = ranges[args.split]
    physical.starts = physical.starts[inside(physical.starts, ranges_here, reserve=8)]
    focus_path = getattr(args, "focus_registration", None)
    focus = None
    if focus_path is not None:
        focus = json.loads(focus_path.read_text(encoding="utf8"))
        if (args.split != "train" or focus["split"] != "train" or focus["reference_sha256"] != ref.sha256
                or getattr(args, "contact_targeted", False)):
            raise ValueError("Focused RSI starts require registered training frames and original frozen behavior")
        frames = torch.as_tensor(focus["frames"], dtype=physical.starts.dtype, device=physical.device)
        if not len(frames) or not torch.isin(frames, physical.starts).all():
            raise ValueError("Focused start was not geometry-qualified in the training phase")
        physical.starts = frames
    if not physical.starts.numel():
        raise ValueError("The registered split has no eight-step geometry-qualified RSI seeds")
    model_ppo, checkpoint_metadata = load_teacher(args.teacher, ref, args.device)
    del checkpoint_metadata
    model_ppo.requires_grad_(False)
    teacher = ExactPPOActor(model_ppo).eval()
    teacher_start = module_hash(model_ppo)
    env = PhysicalReplayEnv(physical)
    end_contact = LastContact(physical)
    physical.batch._wrench_substep_observer = end_contact
    fractions = [float(x) for x in args.fractions.split(",")] if focus is None else focus["fractions"]
    chooser = FrozenBehaviors(args.num_envs,physical.device,seed+150321,fractions,args.random_actor_seed)
    contact_explorer = None
    if getattr(args, "contact_targeted", False):
        from ...mdp import next_goal_index
        from . import contact_exploration
        if not fractions[BEHAVIORS.index("structured_pulse")]:
            raise ValueError("Contact targeting needs a positive structured_pulse fraction")
        contact_seed = seed + 251897
        contact_explorer = contact_exploration.ContactExploration(args.num_envs, physical.device, contact_seed)
        contact_counts = torch.zeros(len(contact_exploration.TARGETS), 5, dtype=torch.long)
        contact_receipt = dict(behavior="structured_pulse", seed=contact_seed, targets=contact_exploration.TARGETS,
                               profile_weights=contact_exploration.PROFILE_WEIGHTS,
                               code_sha256=file_sha(contact_exploration.__file__))
    distribution = torch.tensor(GROUP,device=physical.device,dtype=torch.uint8)
    fk = HandObjectGeometry(model).to(physical.device)
    sim = physics_context(physical).cpu()
    start_col = 0
    for name, width in OBSERVATION_GROUPS:
        if name == 'surface_geometry':
            break
        start_col += width
    surface_columns = slice(start_col, start_col + width)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    xml, meshes = _assemble(ground=False)
    manifest = dict(schema_version=1, status="IN_PROGRESS", split=args.split, run_id=args.run_id, episode_prefix=prefix,
                    seed=seed, behavior_seed=seed+150321, random_actor_seed=args.random_actor_seed, actor_updates=0, critic_updates=0,
                    backend="mujoco_warp", reference_sha256=ref.sha256, teacher_sha256=PPO6000_SHA256,
                    teacher_initial_state_sha256=teacher_start, collector_sha256=file_sha(Path(__file__)),
                    software_versions={pkg:version(pkg) for pkg in ('torch','mujoco','mujoco-warp','warp-lang')},
                    scene_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                    mesh_sha256={k:hashlib.sha256(v).hexdigest() for k,v in sorted(meshes.items())},
                    rsi_sha256=file_sha(args.library/"rsi_qualification.json"), start_ids=physical.starts.tolist(),
                    split_manifest_sha256=file_sha(args.split_manifest), source_reference_states=ref.num_states,
                    split_ranges=ranges, reference_ranges=ranges_here,
                    lane_count=args.num_envs, num_envs=args.num_envs, controls_requested_per_lane=args.controls,
                    sim_shape="N,10 (constant per lane and per run), other data tensors T,N,...", physical_context=sim[0].tolist(),
                    control_hz=50, physics_hz=500, initializations="geometry-qualified physical RSI only",
                    features=["x","u","aux","sim"], target="x1", physical_dtype="float32",
                    behavior_names=BEHAVIORS, fractions=fractions, distribution_names=DISTRIBUTIONS, event_names=EVENTS,
                    contact_mode_names=["none","left","right","both"], contact_measurement="interval any region >0.05N; end mode and max loaded tangential point speed measured at the tenth solve; initial pre-reset history flagged unknown",
                    legacy_reference_exposure="Earlier models used this source demonstration. Splits measure within-clip dynamics generalization.",
                    shards=[])
    if contact_explorer is not None:
        manifest["contact_targeting"] = contact_receipt
    if focus is not None:
        manifest["focused_rsi_registration"] = dict(sha256=file_sha(focus_path), frames=focus["frames"],
                                                     behavior=focus["behavior"], source_receipts=focus["source_receipts"])
    write_json(output/"manifest.json",manifest)
    obs = env.reset()[0]["policy"]
    prev_mode = torch.zeros(args.num_envs,dtype=torch.uint8,device=physical.device)
    known = torch.zeros_like(prev_mode,dtype=torch.bool)
    seen = known.clone()
    audits, prior, prior_tail = [], None, None
    global_counts = dict.fromkeys(HORIZONS,0)
    fk_errors = []
    new_episodes = args.num_envs
    started = perf_counter()
    for start in range(0,args.controls,args.shard_steps):
        data = {}
        fk_errors.append(_sparse_fk(physical,fk))
        count = min(args.shard_steps,args.controls-start)
        for j in range(count):
            x = StateCodec.encode(physical._state)
            aux = previous_wrist_context(physical.history)
            initial_distance = physical._state.surface_distance.abs().flatten(1).amin(-1)
            eid = env.episode_id + prefix
            actor = teacher(obs)
            raw = chooser(actor,obs,eid)
            if contact_explorer is not None:
                target_wrist = physical.ref["wrist_pose_ref"][next_goal_index(physical.progress, physical.num_states)]
                raw = contact_explorer(raw, actor, eid, chooser.kind == BEHAVIORS.index("structured_pulse"),
                                       physical._state.wrist_pose, physical._state.object_pose, target_wrist,
                                       prev_mode, known)
            observations, _, terminated, truncated, info = env.step(raw)
            obs = observations["policy"]
            measured = env.transition
            f = measured["replay_fields"]
            cursor, next_cursor = f["reference_cursor"], f["next_reference_cursor"]
            edge = ~inside(next_cursor,ranges_here,reserve=1) & ~terminated & ~truncated
            done = terminated | truncated | edge
            # The env already reset its own terminations. Only split truncations need an extra physical reset.
            reset_after_solve = done & ~env._auto_reset
            if bool(reset_after_solve.any()):
                obs = env.reset(torch.where(reset_after_solve)[0])[0]["policy"]
            endpoint, tangent, contact_good = end_contact.read()
            x1 = measured["x1"]
            successor_distance = info["terminal_observation"][:,surface_columns].abs().amin(-1)
            mode, flags = contact_labels(x1,initial_distance,successor_distance,f["contact_fraction"],prev_mode,endpoint,tangent,known,seen)
            issued_error = (measured["u"]-measured["c"]).abs().amax(-1)
            valid = measured["valid"] & torch.isfinite(x).all(-1) & torch.isfinite(aux).all(-1) & (issued_error<=2e-5)
            row = dict(x=x,x1=x1,u=measured["u"],aux=aux,valid=valid,done=done,episode_id=eid,
                       cursor=cursor.to(torch.int32),next_cursor=next_cursor.to(torch.int32),behavior=chooser.kind.byte(),
                       distribution=distribution[chooser.kind],contact_mode=mode,current_contact_mode=prev_mode,
                       current_contact_known=known,end_contact_mode=endpoint,contact_label_valid=contact_good & measured["valid"],
                       contact_events=flags,loaded_tangent_speed_mps=tangent,penetration_m=f["penetration_m"],
                       hand_peak_normal_n=f["peak_normal_force"].unflatten(-1,(2,6)).amax(-1),
                       elapsed_s=env._elapsed,physical_substeps=f["physical_substeps"].to(torch.int16),
                       issued_max_error=issued_error,task_failure=f["task_failure"],numerical_failure=f["numerical_failure"],
                       overflow=f["solver_overflow"],command_infeasible=f["command_infeasible"],split_boundary=edge,dropped=f["dropped"])
            if contact_explorer is not None:
                row["contact_target"] = contact_explorer.target.byte()
            if not data:
                data = {key:value.new_empty((count,*value.shape)) for key,value in row.items()}
            for key,value in row.items():
                data[key][j].copy_(value)
            known = ~done & contact_good & measured["valid"]
            prev_mode = torch.where(known,endpoint,0)
            seen = (seen | (mode != 0)) & known
        shard = {key:value.cpu() for key,value in data.items()}
        shard["sim"] = sim
        if not inside(shard['cursor'],ranges_here,reserve=1).all():
            raise ValueError('Out-of-partition source or endpoint reached the acquisition shard')
        snapshot = audit_shard(shard,prior)
        if contact_explorer is not None:
            measured_modes = shard["valid"] & shard["contact_label_valid"]
            endpoint = shard["end_contact_mode"]
            for profile in range(len(contact_counts)):
                select = shard["contact_target"] == profile
                contact_counts[profile] += torch.stack((
                    select.sum(), (select & shard["valid"]).sum(), (select & measured_modes).sum(),
                    (select & measured_modes & (endpoint == 2)).sum(),
                    (select & measured_modes & (endpoint == 3)).sum(),
                ))
        audits.append(snapshot)
        prior = {k:shard[k][-1].clone() for k in ("episode_id","cursor","done","valid","x","x1","u","aux")}
        short = {k:shard[k] for k in ("episode_id","cursor","done","valid")}
        tail_len = len(prior_tail["valid"]) if prior_tail is not None else 0
        joined = {k:torch.cat((prior_tail[k],v)) if prior_tail is not None else v for k,v in short.items()}
        for h in HORIZONS:
            counts = windows(joined,h)
            global_counts[h] += int(counts[max(0,tail_len-h+1):].sum())
        prior_tail = {k:v[-(max(HORIZONS)-1):].clone() for k,v in joined.items()}
        # Count distinct *observed* episodes; the reset after the last acquired row is unobserved.
        new_episodes += int(shard["done"][:-1].sum()) if start+count==args.controls else int(shard["done"].sum())
        path = output / f"shard_{len(audits)-1:05d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"data":shard,"split":args.split,"run_id":args.run_id,"first_tick":start},tmp)
        tmp.replace(path)
        manifest["shards"].append(dict(file=path.name,path=path.name,sha256=file_sha(path),first_tick=start,
                                       steps=count,num_envs=args.num_envs,valid=snapshot["valid"]))
        write_json(output/"manifest.json",manifest)
        print(json.dumps(dict(split=args.split,controls=(start+count)*args.num_envs,valid=sum(r["valid"] for r in audits),
                              shards=len(audits),elapsed_s=perf_counter()-started)),flush=True)
    metrics = summarize(audits)
    seconds = perf_counter()-started
    teacher_end = module_hash(model_ppo)
    if teacher_end != teacher_start:
        raise RuntimeError('Frozen PPO6000 parameters or observation normalizer changed during collection')
    audit = dict(status="PASS",attempted_controls=args.controls*args.num_envs, completed_controls=metrics["complete"],
                 valid_transitions=metrics["valid"],physical_episodes=new_episodes,window_counts=global_counts,
                 sparse_fk_max_error_m=max(fk_errors),sparse_fk_cases=len(fk_errors)*min(8,args.num_envs),
                 wall_seconds=seconds,control_transitions_per_second=args.controls*args.num_envs/seconds,
                 torch_gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(physical.device),
                 torch_gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(physical.device),
                 device_memory_free_total_bytes=list(torch.cuda.mem_get_info(physical.device)),**metrics)
    if contact_explorer is not None:
        columns = ("controls_attempted", "valid_transitions", "known_load_endpoint", "right_only", "bilateral")
        audit["contact_target_profiles"] = {
            name: dict(zip(columns, row, strict=True))
            for name, row in zip(contact_exploration.TARGETS, contact_counts.tolist(), strict=True)
        }
    write_json(output/"replay_audit.json",audit)
    manifest.update(status="PASS",audit="replay_audit.json",audit_sha256=file_sha(output/"replay_audit.json"),
                    teacher_final_state_sha256=teacher_end,
                    attempted_controls=audit["attempted_controls"],valid_transitions=metrics["valid"],window_counts=global_counts)
    write_json(output/"manifest.json",manifest)
    del physical.batch._wrench_substep_observer
    return audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference","--library",dest="library",type=Path,default=DEFAULT_LIBRARY)
    cli.add_argument("--teacher",type=Path,default=DEFAULT_TEACHER)
    cli.add_argument("--split-manifest","--manifest",dest="split_manifest",type=Path)
    cli.add_argument("--split",choices=SPLITS)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--num-envs",type=int,default=512)
    cli.add_argument("--controls",type=int,default=2048)
    cli.add_argument("--shard-steps",type=int,default=64)
    cli.add_argument("--device",default="cuda:0")
    cli.add_argument("--seed",type=int,default=31049)
    cli.add_argument("--run-id",type=int)
    cli.add_argument("--audit-dir",type=Path,action="append",help="Verify an existing sealed run. Repeat to crosscheck partitions.")
    cli.add_argument("--audit-report",type=Path)
    cli.add_argument("--fractions",default="0.35,0.30,0.20,0.05,0.05,0.05")
    cli.add_argument("--random-actor-seed",type=int,default=38171)
    cli.add_argument("--contact-targeted", action="store_true",
                     help="Use frozen contact-directed controls for structured-pulse episodes")
    cli.add_argument("--focus-registration", type=Path,
                     help="Use the registered train-only subset of legal starts and its frozen behavior")
    args=cli.parse_args()
    if args.audit_dir:
        report=verify_datasets(args.audit_dir)
        if args.audit_report:
            write_json(args.audit_report,report)
        print(json.dumps(report),flush=True)
        return
    if args.split is None or args.split_manifest is None or args.output is None or args.run_id is None:
        cli.error('Acquisition requires --split, --split-manifest, --output, and --run-id')
    collect(args)


if __name__=="__main__":
    main()
