"""Reviewer F: independent no-reset full-timeline policy rollout and metric oracle.

Uses the product environment and checkpoint network, but neither its evaluator,
its summaries, nor its object-write auditor. Wraps the real solver for observation.
Any writes/assistance, missing interval, drop, or failed threshold prevents PASS.
Task termination is recorded; it does not silently censor subsequent safe solves.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
import types


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / 'source'))
    for name in ['dexgym', 'dexgym.tasks', 'dexgym.tasks.direct']:
        m = types.ModuleType(name)
        m.__path__ = [str(repo / 'source' / name.replace('.', '/'))]
        sys.modules[name] = m
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from dexgym.tasks.direct.bimanual_hoi_s0.env import EnvConfig, TrackingEnv
    from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import load_checkpoint_models, to_observation
    reference = repo / 'data/hoi/processed/remote_control_0820_take01/reference.npz'
    expected_ref = '703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33'
    if hashlib.sha256(reference.read_bytes()).hexdigest() != expected_ref:
        raise ValueError('Frozen reference SHA mismatch')
    qualification = json.loads(args.qualification.read_text())['native' if args.device == 'cpu' else 'warp']
    if qualification['status'] != 'PASS' or qualification['reference_sha256'] != expected_ref:
        raise ValueError('Actual backend RSI report is not qualified for this reference')
    if 0 not in qualification['eligible_start_ids_by_control_horizon']['1232']:
        raise ValueError('Frame zero is not qualified for the requested 1232 intervals')
    env = TrackingEnv(EnvConfig(num_envs=1, device=args.device, horizon=1232, gravity=1.,
                                contacts_per_world=128, constraints_per_world=512, capture_physics=False),
                      reference_path=reference, qualified_frames=np.array([0], dtype=np.int64))
    actor, _, checkpoint = load_checkpoint_models(args.checkpoint, env.device)
    if checkpoint['reference_sha256'] != expected_ref:
        raise ValueError('Checkpoint reference mismatch')
    args.output.mkdir(parents=True, exist_ok=False)

    def arr(v):
        return v.detach().cpu().numpy().copy() if torch.is_tensor(v) else np.asarray(v).copy()

    @contextmanager
    def audit_solver():
        if env.device.type == 'cpu':
            import mujoco as solver
            data = env.batch.physics.data[0]
            method = 'mj_step'
            read = lambda value: np.asarray(value).copy()
        else:
            import mujoco_warp as solver
            import warp as wp
            data = env.batch.data
            method = 'step'
            read = lambda value: wp.to_torch(value).detach().cpu().numpy().copy()
        layout, model = env.batch.layout, env.model

        def snapshot():
            return dict(qpos=read(data.qpos).reshape(-1, model.nq)[0, layout.object_qpos],
                        qvel=read(data.qvel).reshape(-1, model.nv)[0, layout.object_qvel],
                        external_wrench=read(data.xfrc_applied).reshape(-1, model.nbody, 6)[0, layout.object_body_id],
                        generalized_force=read(data.qfrc_applied).reshape(-1, model.nv)[0, layout.object_qvel],
                        time=float(read(data.time).reshape(-1)[0]))

        state = dict(expected=snapshot(), solves=0, clock_error=0., failure=None)
        original = getattr(solver, method)

        def verify():
            now = snapshot()
            for field in ['qpos', 'qvel', 'time']:
                if not np.array_equal(now[field], state['expected'][field]):
                    state['failure'] = f'Object {field} changed outside solver at solve {state["solves"]}'
                    raise RuntimeError(state['failure'])
            for field in ['external_wrench', 'generalized_force']:
                if np.any(now[field] != 0):
                    state['failure'] = f'Object assistance in {field} at solve {state["solves"]}'
                    raise RuntimeError(state['failure'])
            return now

        def real_step(model_arg, data_arg, *a, **kw):
            if data_arg is not data:
                return original(model_arg, data_arg, *a, **kw)
            before = verify()
            result = original(model_arg, data_arg, *a, **kw)
            after = snapshot()
            if not all(np.isfinite(v).all() for v in after.values()):
                state['failure'] = 'Nonfinite solver output'
                raise RuntimeError(state['failure'])
            state['clock_error'] = max(state['clock_error'], abs(after['time'] - before['time'] - .002))
            if state['clock_error'] > 3e-6:
                state['failure'] = 'Solver did not advance 2 ms'
                raise RuntimeError(state['failure'])
            state['solves'] += 1
            state['expected'] = after
            return result

        setattr(solver, method, real_step)
        try:
            yield state, verify
        finally:
            setattr(solver, method, original)

    def run(mode):
        obs = env.reset(0)
        gravity = arr(env.batch.gravity()).reshape(-1, 3)[0]
        if not np.allclose(gravity, [0., 0., -9.81], atol=1e-6, rtol=0):
            raise ValueError('Final replay is not at Earth gravity')
        records, failure = [], None
        initial = arr(env._state.object_pose)[0]
        with torch.inference_mode(), audit_solver() as (audit, verify):
            t0 = audit['expected']['time']
            for frame in range(1, 1233):
                try:
                    raw = torch.zeros(1, 52, device=env.device) if mode == 'zero' else actor(to_observation(obs))
                    step = env.step(raw, auto_reset=False)
                    now = verify()
                    cursor = int(step.transition.progress.cursor[0])
                    if cursor != frame:
                        raise RuntimeError(f'Cursor {cursor} differs from required interval {frame}')
                    state = step.state
                    records.append(dict(frame=frame, time=now['time'] - t0,
                                        object_pose=arr(state.object_pose)[0], object_twist=arr(state.object_twist)[0],
                                        wrist_pose=arr(state.wrist_pose)[0], finger_q=arr(state.finger_q)[0],
                                        issued_wrist_pose=arr(step.action.issued.wrist_pose)[0], raw_action=arr(raw)[0],
                                        bounded_action=arr(step.action.bounded_action)[0],
                                        contact_fraction=arr(step.contacts.fraction)[0],
                                        contact_force=arr(step.contacts.peak_normal_force)[0],
                                        object_penetration=float(step.contacts.object_penetration[0]),
                                        self_penetration=float(step.contacts.self_penetration[0]),
                                        cross_penetration=float(step.contacts.cross_penetration[0]),
                                        dropped=bool(step.dropped[0]), failure=bool(step.transition.failure[0]),
                                        overflow=bool(step.contacts.overflow[0]), numerical=bool(step.transition.numerical_failure[0])))
                    obs = step.observation
                    if records[-1]['numerical'] or records[-1]['overflow']:
                        raise RuntimeError('Numerical failure or contact overflow')
                    if frame % 100 == 0:
                        print(json.dumps(dict(mode=mode, completed=frame, requested=1232, solver_steps=audit['solves'])), flush=True)
                except Exception:
                    failure = dict(attempted_frame=frame, traceback=traceback.format_exc())
                    break
        trace = {k: np.asarray([r[k] for r in records]) for k in records[0]} if records else {}
        trace.update(initial_object_pose=initial, planned_frames=np.arange(1, 1233), gravity=gravity)
        np.savez_compressed(args.output / (mode + '.npz'), **trace)
        result = dict(requested_intervals=1232, actual_intervals=len(records), coverage=len(records)/1232,
                      planned_duration_s=24.64, observed_duration_s=float(records[-1]['time']) if records else 0.,
                      reset_calls_during_rollout=0, failure=failure, physics_solves=audit['solves'],
                      object_write_audit=audit['failure'], maximum_physics_tick_error_s=audit['clock_error'],
                      full_time_metrics=None, observed_time_metrics=None, original_tracking_targets_pass=False)
        if records:
            target = env.reference.object_pose_ref[trace['frame']]
            pos = np.linalg.norm(trace['object_pose'][:, :3] - target[:, :3], axis=-1)*1000
            rot = np.rad2deg((Rotation.from_quat(target[:, 3:]).inv() * Rotation.from_quat(trace['object_pose'][:, 3:])).magnitude())
            metrics = dict(position_rmse_mm=float(np.sqrt(np.mean(pos**2))), position_p95_mm=float(np.percentile(pos, 95)),
                           rotation_rmse_deg=float(np.sqrt(np.mean(rot**2))), rotation_p95_deg=float(np.percentile(rot, 95)),
                           position_max_mm=float(pos.max()), rotation_max_deg=float(rot.max()))
            def dist(v):
                return dict(rms=float(np.sqrt(np.mean(v**2))),p95=float(np.percentile(v,95)),maximum=float(np.max(v)))
            def relative(a,b):
                basis=Rotation.from_quat(a[:,3:]).inv()
                return np.c_[basis.apply(b[:,:3]-a[:,:3]),(basis*Rotation.from_quat(b[:,3:])).as_quat()]
            def pose_delta(a,b):
                return dict(position_mm=dist(np.linalg.norm(a[:,:3]-b[:,:3],axis=-1)*1000),
                            rotation_deg=dist(np.rad2deg((Rotation.from_quat(a[:,3:]).inv()*Rotation.from_quat(b[:,3:])).magnitude())))
            wrists=env.reference.wrist_pose_ref[trace['frame']]
            residual_pos=np.linalg.norm(trace['issued_wrist_pose'][...,:3]-wrists[...,:3],axis=-1)*1000
            residual_rot=np.rad2deg((Rotation.from_quat(wrists[...,3:].reshape(-1,4)).inv()*Rotation.from_quat(
                trace['issued_wrist_pose'][...,3:].reshape(-1,4))).magnitude())
            all_obj=np.vstack([initial,trace['object_pose']])
            cum_rot=np.rad2deg((Rotation.from_quat(all_obj[:-1,3:]).inv()*Rotation.from_quat(all_obj[1:,3:])).magnitude()).sum()
            velocity_error=trace['object_twist']-env.reference.object_twist_ref[trace['frame']]
            mask=env.reference.contact_mask[trace['frame']]
            active=trace['contact_fraction']>0
            denominator=mask.sum(axis=0)
            coverage=np.divide((mask&active).sum(axis=0),denominator,out=np.zeros((2,6)),where=denominator>0)
            metrics.update(wrist_residual_mm=dist(residual_pos),wrist_residual_deg=dist(residual_rot),
                cumulative_object_rotation_deg=float(cum_rot),linear_velocity_error_m_s=dist(np.linalg.norm(velocity_error[:,:3],axis=-1)),
                angular_velocity_error_rad_s=dist(np.linalg.norm(velocity_error[:,3:],axis=-1)),
                action_saturation_fraction=float(np.mean(np.abs(trace['bounded_action'])>=.999)),
                contact_peak_force_n=dist(trace['contact_force']),contact_switch_count=np.count_nonzero(np.diff(active.astype(int),axis=0),axis=0).tolist(),
                target_contact_coverage=coverage.tolist(),target_contact_denominator=denominator.tolist(),
                wrist_pair=pose_delta(relative(trace['wrist_pose'][:,0],trace['wrist_pose'][:,1]),relative(wrists[:,0],wrists[:,1])),
                object_relative_wrist={name:pose_delta(relative(trace['wrist_pose'][:,i],trace['object_pose']),relative(wrists[:,i],target))
                                       for i,name in enumerate(['left','right'])})
            drop_ids = trace['frame'][trace['dropped']]
            failure_ids = trace['frame'][trace['failure']]
            result.update(observed_time_metrics=metrics, first_drop_frame=int(drop_ids[0]) if len(drop_ids) else None,
                          first_failure_frame=int(failure_ids[0]) if len(failure_ids) else None,
                          maximum_control_clock_error_s=float(np.max(np.abs(trace['time'] - trace['frame']*.02))),
                          contact_fraction_by_hand_region=trace['contact_fraction'].mean(axis=0).tolist(),
                          positive_force_counts_by_hand_region=(trace['contact_force']>0).sum(axis=0).tolist(),
                          maximum_penetration_m={k: float(trace[k].max()) for k in ['object_penetration','self_penetration','cross_penetration']})
            if len(records) == 1232:
                result['full_time_metrics'] = metrics
            result['original_tracking_targets_pass'] = bool(len(records) == 1232 and failure is None and audit['failure'] is None
                and audit['solves'] == 12320 and not len(drop_ids) and not len(failure_ids)
                and result['maximum_control_clock_error_s'] < .01
                and metrics['position_rmse_mm'] <= 15 and metrics['position_p95_mm'] <= 30
                and metrics['rotation_rmse_deg'] <= 15 and metrics['rotation_p95_deg'] <= 30)
        return result

    source = repo / 'source/dexgym/tasks/direct/bimanual_hoi_s0'
    manifest = dict(reviewer='Agent F', command=sys.argv,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    checkpoint_update=checkpoint['update'], checkpoint_training_transitions=checkpoint['transitions'],
                    reference_sha256=expected_ref, device=args.device, capture_physics=False,
                    source_commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha256={str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source.rglob('*.py')},
                    cases={})
    for mode in ['zero', 'policy']:
        manifest['cases'][mode] = run(mode)
        manifest['status'] = 'PASS' if manifest['cases'].get('policy', {}).get('original_tracking_targets_pass') else 'FAIL'
        (args.output / 'reviewer_checkpoint.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        print(json.dumps({mode: manifest['cases'][mode]}, allow_nan=False), flush=True)
    return 0 if manifest['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
