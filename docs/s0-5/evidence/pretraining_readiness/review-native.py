import gzip, json, math, sys, hashlib
from collections import Counter, deque
from pathlib import Path

run = Path(sys.argv[1])
receipt = json.loads((run / 'receipt.json').read_bytes())
window = receipt['window']
zoh_ns = 2_000_000
period_ns = 20_000_000
first = window['hmb_cutoff_start_ns']
last = window['hmb_cutoff_stop_exclusive_ns']
teleop_tolerance = receipt['clock']['actuation_grid_lead_offset_ns']
assert receipt['scope'] == 'DIAGNOSTIC_ONLY'
assert receipt['historical_ros_schedule'] == 'UNOBSERVED'
assert receipt['formal_coverage_credit'] is False
assert receipt['full']['plan_ticks'] == 4844
assert receipt['full']['partitions'] == 13
assert receipt['native_events'] == {'left': 11621, 'right': 11621}
for name, sha in receipt['artifact_sha256'].items():
    with (run / name).open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == sha, name
start = json.loads((run / 'start.json').read_bytes())
assert start['scope'] == 'DIAGNOSTIC_ONLY'
assert start['historical_clock_ns'] == first
for hand in start['native_start_sources']:
    if hand is not None:
        assert hand['receive_ns'] <= first
def rows(path):
    with gzip.open(run / path, 'rt', encoding='utf-8') as stream:
        yield from map(json.loads, stream)

def vector(values, size=54):
    assert len(values) == size and all(map(math.isfinite, values))
    return values

def near(a, b, epsilon=2e-7):
    assert len(a) == len(b)
    return max(abs(x-y) for x,y in zip(a,b)) <= epsilon

def causal(queue, tick, field):
    return next((item for item in reversed(queue) if 0 <= tick-item[field] < zoh_ns), None)

start_wall_sim, start_count, start_peak_hand = 0., 0, 0.
start_final = None
start_stages = Counter()
for position in rows('start-events.jsonl.gz'):
    assert position['stage'] == len(start_stages) or position['stage'] == len(start_stages) - 1
    start_count += 1
    start_stages[position['stage']] += 1
    sample_sec = position['sim_time_s']
    difference = sample_sec - start_wall_sim
    assert abs(difference/0.002-round(difference/0.002)) < 1e-6 and 0 <= difference < .004001
    if difference > .000001:
        assert position['proof'] == 'PERMIT' or position['hold_proof'] == 'PERMIT'
    if position['qd_measured'] is not None:
        start_peak_hand = max(start_peak_hand,max(map(abs,vector(position['qd_measured'])[14:])))
    start_wall_sim = sample_sec
    start_final = position
if start['stages']:
    assert start_final is not None
    assert abs(start['stages'][-1]['sim_time_s']-start_wall_sim) < 1e-10
if start['status']=='START_REACHED':
    assert len(start['stages']) == len(start_stages) == 11
    assert all(stage['dwell_ticks'] >= 5 for stage in start['stages'])

step_status, row_status, receipts = Counter(), Counter(), Counter()
measured, proposals = deque(maxlen=3), deque(maxlen=3)
last_issued, last_applied, last_observed_q, last_actual_ns = None, None, None, None
physics = iter(rows('physical.jsonl.gz'))
limits = [1.35]*14 + [5.]*40
servo_alpha = [-math.expm1(-.002/.016)]*14 + [1.]*40
actual_min = float('inf')
accel_max = 0.
peak_arm_hand_speed = [0.,0.]
row_priority = ('FAILED','UNKNOWN','FALLBACK','HOLD','PARTIAL','RECOVERING','NOT_EXECUTED','ACTIVE')
last_published = {'left':None, 'right':None}
max_timing_delta = 0
max_nominal_issued_delta = max_measured_issued_delta = 0.
command_changes = 0
for j, row in enumerate(rows('signed-ticks.jsonl.gz')):
    tick = row['tick_ns']
    key = row['partition'], row['partition_tick'], tick
    assert first <= tick < last, (j,tick)
    control = first + j*period_ns + teleop_tolerance
    delta = control-tick
    assert 0 <= delta <= 2*teleop_tolerance, (j, delta)
    max_timing_delta = max(max_timing_delta, delta)
    assert row['control_cutoff_ns'] == control
    strict = causal(measured, tick, 'available_ns')
    assert row['observed_at_signed_tick'] == strict, j
    receipts.update(plan_ticks=1, hmb_joint_valid_ticks=int(row['joint_valid']),
                    hmb_five_frame_candidate_ticks=int(row['five_frame_candidate']),
                    strict_feedback_ticks=int(strict is not None))
    if strict is not None:
        assert row['actual_geometry'] is not None
    else:
        assert row['actual_geometry'] is None
    nom = causal(proposals, tick, 'control_ns')
    ref = row['native_nominal']
    assert (nom is None) == (ref is None), j
    if nom is not None:
        assert nom['q_nominal'] == ref['q_nominal'] and nom['control_ns'] == ref['control_ns'], j
    receipts.update(nominal_reference_ticks=int(ref is not None))
    interval = Counter()
    count = 0
    contact = penetration = False
    changed = rejoining = False
    for sub in range(10):
        pulse = next(physics)
        control_ns = control + sub*zoh_ns
        assert key == (pulse['partition'],pulse['partition_tick'],pulse['tick_ns'])
        assert pulse['substep'] == sub and pulse['control_ns'] == control_ns
        for event in pulse['native_driver_events']:
            side = event['side']
            assert event['receive_ns'] <= control_ns
            if last_published[side] is not None:
                assert last_published[side] <= event['receive_ns']
            last_published[side] = event['receive_ns']
        for event in pulse['wuji']:
            if event:
                assert event['receive_ns'] <= control_ns
                vector(event['q_wuji_raw'],20)
                vector(event['q_wuji_filtered'],20)
        interval[pulse['status']] += 1
        if pulse.get('q_nominal') is not None:
            proposals.append(pulse)
            vector(pulse['q_nominal'])
            assert pulse['marvin_updated'] == (sub%2 == 0)
            if sub == 0:
                assert row['interval_native_nominal']['q_nominal'] == pulse['q_nominal']
        nstep = pulse.get('physical_steps',0)
        assert nstep in {0,1}
        count += nstep
        changed |= pulse.get('command_advanced',False)
        rejoining |= any(pulse.get('rejoining_groups', ()))
        if pulse.get('command_advanced'):
            command_changes += 1
        if not nstep:
            assert pulse.get('observation') is None
            continue
        assert pulse['proof'] == 'PERMIT' or pulse['hold_proof'] == 'PERMIT', key
        obs = pulse['observation']
        if obs is None:
            assert pulse['physical_event'] != 0
            continue
        assert obs['available_ns'] == control_ns + zoh_ns
        issue, applied, measured_q, vel = [vector(obs[name]) for name in ('q_issued','q_applied','q_measured','qd_measured')]
        vector(obs['tau_measured'])
        vector(obs['actuator_ctrl'])
        assert pulse['q_issued'] == issue, key
        pre_issue, pre_filter, pre_measured = [vector(values) for values in pulse['pre_issue_snapshot']]
        if j == 0 and sub == 0:
            assert near(pre_measured,vector(start_final['q_measured']),1e-12)
        if last_actual_ns == control_ns:
            assert near(pre_issue, last_issued, 1e-12)
            assert near(pre_filter, last_applied)
            assert near(pre_measured, last_observed_q, 1e-12)
        assert near(applied, [p+a*(q-p) for p,q,a in zip(pre_filter,issue,servo_alpha)]), key
        max_nominal_issued_delta = max(max_nominal_issued_delta, max(abs(a-b) for a,b in zip(pulse['q_nominal'], issue)))
        max_measured_issued_delta = max(max_measured_issued_delta, max(abs(a-b) for a,b in zip(measured_q,issue)))
        actual_min = min(actual_min, float(obs['minimum_gap_m']))
        peak_arm_hand_speed = [max(peak_arm_hand_speed[0],max(map(abs,vel[:14]))),
                               max(peak_arm_hand_speed[1],max(map(abs,vel[14:])))]
        if 'qdd_measured' in obs:
            accel_max = max(accel_max,max(map(abs, vector(obs['qdd_measured'])[14:])))
        contact |= any(obs['contact'])
        penetration |= obs['penetration_m'] > 0
        receipts.update(observed_physical_endpoints=1, actual_pair_contact_steps=int(bool(obs['contact_pairs'])),
                        reported_contact_feature_steps=int(any(obs['contact'])),
                        penetrated_steps=int(obs['penetration_m'] > 0),
                        fault_events=int(pulse['physical_event'] != 0),
                        measured_axis_speed_exceeded_steps=int(any(abs(v)>cap+2e-5 for v,cap in zip(vel,limits))))
        if not pulse['physical_event']:
            measured.append(obs)
            last_issued,last_applied,last_observed_q,last_actual_ns = issue,applied,measured_q,control_ns+zoh_ns
    assert row['substep_status'] == interval and row['physical_substeps'] == count
    assert row['status'] == next(state for state in row_priority if interval[state]), key
    assert row['active_motion'] == changed and row['recovering'] == rejoining
    assert row['observed_contact'] == contact and row['observed_penetration'] == penetration
    step_status.update(interval)
    row_status[row['status']] += 1
    receipts.update(physical_substeps=count, full_physical_ticks=int(count == 10),
                    contact_ticks=int(contact), penetration_ticks=int(penetration),
                    recovering_ticks=int(rejoining), active_motion_ticks=int(changed),
                    legal_active_nominal_ticks=int(interval['ACTIVE'] == 10 and row['joint_valid']),
                    diagnostic_five_frame_ticks=int(row['history_eligible']))
assert next(physics,None) is None
assert row_status == receipt['statuses_signed_50hz']
assert step_status == receipt['statuses_control_500hz']
assert all(receipts[k] == v for k,v in receipt['historical'].items()), (receipts,receipt['historical'])
assert receipts['plan_ticks'] == window['plan_ticks'] == 4804
assert receipts['hmb_joint_valid_ticks'] == 4794
assert receipts['hmb_five_frame_candidate_ticks'] == 4708
if receipts['physical_substeps']:
    assert abs(peak_arm_hand_speed[1]-receipt['peak_hand_speed_rad_s']) < 1e-9
    if math.isfinite(actual_min):
        assert abs(actual_min-receipt['min_observed_clearance_m']) < 1e-9
print(json.dumps({'rows':dict(row_status),'steps':dict(step_status),
      'independent_counts':dict(receipts),'peak_arm_hand_rad_s':peak_arm_hand_speed if receipts['physical_substeps'] else None,
      'start_records':start_count,'start_sim_seconds':start_wall_sim,
      'start_sampled_finger_speed_rad_s':start_peak_hand if start_count else None,
      'continuous_hand_accel_peak_rad_s2':accel_max if receipts['physical_substeps'] else None,
      'min_actual_gap_m':actual_min if math.isfinite(actual_min) else None,
      'max_actuation_after_signed_tick_ns':max_timing_delta,'issued_command_changes':command_changes,
      'max_abs_nominal_to_issued_rad':max_nominal_issued_delta,'max_abs_issued_to_measured_rad':max_measured_issued_delta,
      'hashes_verified':len(receipt['artifact_sha256'])},indent=2))
