import gzip, json, math, sys, hashlib
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
summary = json.loads((run/'summary.json').read_bytes())
ledger = run/'rows.jsonl.gz'
with ledger.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest() == summary['sha256']['ledger']
assert summary['scope'] == 'ROOT05_KINEMATIC_DIAGNOSTIC_ONLY'
assert summary['formal_coverage_credit'] is False
assert summary['physics_substeps'] == 0
assert summary['wrist_convention'] == 'WRIST_PROXY_ONLY'
home = summary['signed_home_q_rad']
dt_ns = summary['path_duration_ns']
step_s = dt_ns*1e-9
max_qd = [0.]*54
max_qdd = [0.]*54
counts = Counter()
previous_q, previous_end = home,None
previous_tick, window_idx = None,0
has_terminated = False

def near(a,b,eps=2e-10):
    return len(a)==len(b) and max((abs(x-y) for x,y in zip(a,b)),default=0.) <= eps

def vec(x):
    assert len(x)==54 and all(math.isfinite(y) for y in x)
    return x

with gzip.open(ledger,'rt',encoding='utf-8') as fp:
    for row in map(json.loads,fp):
        status=row['status']
        tick=row['input_cutoff_ns']
        morphology=row['ROBOT_MORPHOLOGY_TARGET']
        accepted=row['ROBOT_FEASIBLE_TARGET']
        interval=row['kinematic_interval']
        counts['total']+=1
        counts[status]+=1
        if previous_tick is not None:
            assert previous_tick<tick
        previous_tick=tick
        for time in row['source_identity']['arrival_ns']:
            if time is not None:
                assert time<=tick
        if row['start_window_row'] is None:
            assert status=='OUTSIDE_START_WINDOW' and not interval and not accepted
            continue
        assert row['start_window_row'] == window_idx
        window_idx += 1
        if accepted:
            counts[accepted['status']]+=1
        if morphology:
            counts['MORPHOLOGY_TARGET_ROWS']+=1
        if interval is None:
            if status=='UNKNOWN_GENERATION_CHANGE':
                assert not has_terminated and not accepted
                has_terminated = True
            if status in {'TERMINATED_AFTER_UNPROVEN_HOLD','TERMINATED_WITHOUT_QUALIFIED_RESUME'}:
                assert has_terminated and not accepted
            continue
        assert interval['start_ns'] >= tick
        if previous_end is not None:
            assert interval['start_ns'] >= previous_end
        assert interval['end_ns']-interval['start_ns']==dt_ns
        assert near(vec(interval['start_q_rad']),previous_q)
        end_q = interval.get('end_q_rad')
        if end_q is None:
            assert status=='UNKNOWN_HOLD_UNPROVEN' and not accepted
            has_terminated = True
            continue
        assert not has_terminated
        assert interval['attempts'][-1]['result']=='PERMIT'
        assert interval['endpoint']['feasible']
        assert interval['endpoint']['collision_clearance_m'] >= .0005
        step_q = [abs(a-b) for a,b in zip(previous_q,vec(end_q))]
        calculated_speed = [1.875*d/step_s for d in step_q]
        calculated_accel = [10/math.sqrt(3)*d/step_s**2 for d in step_q]
        assert near(calculated_speed,interval['peak_abs_qd_rad_s'])
        assert near(calculated_accel,interval['peak_abs_qdd_rad_s2'])
        assert all(v<=cap+1e-10 for v,cap in zip(calculated_speed,summary['speed_limit_rad_s']))
        if not any(d>1e-9 for d in step_q):
            counts['stationary_certified_intervals'] += 1
            if accepted:
                counts['stationary_intervals_with_reported_target'] += 1
        if accepted:
            assert near(vec(accepted['q_rad']),end_q)
            if 'dynamic_tracking_qualified' in accepted:
                assert accepted['dynamic_tracking_qualified'] is False
            if accepted['status']=='CERTIFIED_HOLD_ONLY':
                assert not any(d>1e-9 for d in step_q)
        for side, mask in enumerate(row['raw_manus_mask']):
            if mask:
                assert ('left','right')[side] in row['HUMAN_FUNCTIONAL_INTENT']['hands']
        max_qd = list(map(max,zip(max_qd,calculated_speed)))
        max_qdd = list(map(max,zip(max_qdd,calculated_accel)))
        previous_q,previous_end=end_q,interval['end_ns']

assert counts['total'] == summary['full']['plan_ticks'] == 4844
assert window_idx==summary['window']['plan_ticks']==4804
assert near(max_qd,summary['peak_abs_velocity_rad_s'])
assert near(max_qdd,summary['peak_abs_acceleration_rad_s2'])
print(json.dumps({'counts':dict(counts),'window_rows':window_idx,
                  'kinematic_peak_arm_hand_qd_rad_s':[max(max_qd[:14]),max(max_qd[14:])],
                  'kinematic_peak_arm_hand_qdd_rad_s2':[max(max_qdd[:14]),max(max_qdd[14:])],
                  'local_ledger_sha_verified':True},indent=2))
