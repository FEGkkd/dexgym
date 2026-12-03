"""Independent receipt arithmetic and SciPy metrics from actual P2 trajectory files."""
import hashlib
import json
import math
from pathlib import Path
import sys

WORKSPACE=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(WORKSPACE/'implementation/marvin54_runtime'))
import numpy as np
from scipy.spatial.transform import Rotation

repo=WORKSPACE/'implementation/dexgym-v1d-main'
root=repo/'docs/bimanual_hoi_s0/v1d/evidence'
p2=root/'pose_tracking_p2'
out=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
official=read(p2/'d7_pose_seed49_p2_a/policy_evaluation.json')
independent=read(p2/'d7_pose_seed49_p2_a_independent/reviewer_checkpoint.json')
with np.load(repo/'data/hoi/processed/remote_control_0820_take01/reference.npz',allow_pickle=False) as f:
    ref={k:f[k].copy() for k in ['object_pose_ref','object_twist_ref','wrist_pose_ref']}
errors=[]
def require(ok,message):
    if not ok:errors.append(message)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(actual,ids):
    target=ref['object_pose_ref'][ids]
    pos=np.linalg.norm(actual[:,:3]-target[:,:3],axis=-1)*1000
    rot=np.rad2deg((Rotation.from_quat(target[:,3:]).inv()*Rotation.from_quat(actual[:,3:])).magnitude())
    return dict(position_rmse_mm=float(np.sqrt(np.mean(pos**2))),position_p95_mm=float(np.percentile(pos,95)),
                position_max_mm=float(pos.max()),rotation_rmse_deg=float(np.sqrt(np.mean(rot**2))),
                rotation_p95_deg=float(np.percentile(rot,95)),rotation_max_deg=float(rot.max())),pos,rot
def compare(got,expected,tol=1e-7):
    delta={k:abs(got[k]-expected[k]) for k in got}
    require(max(delta.values())<tol,'Metric discrepancy above tolerance: '+str(delta))
    return delta
def first_id(ids,condition):
    values=ids[np.asarray(condition,dtype=bool)]
    return int(values[0]) if len(values) else None
def sustained(ids,condition,count=10):
    run=0
    for i,active in zip(ids,condition,strict=True):
        run=run+1 if active else 0
        if run>=count:return int(i)
    return None

report=dict(reviewer='Agent F',scope='P2 receipt consistency and independent trace metric recomputation; no new policy execution',
    checkpoint_sha256=official['checkpoint_sha256'],training=[],windows=[],trace_checks={},source_mismatches=[],issues=[])
for filename,expected in independent['source_sha256'].items():
    data=(repo/filename).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected and hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()!=expected:
        report['source_mismatches'].append(filename)
require(not report['source_mismatches'],'Runtime source differs from local audited source after LF normalization')
require(digest(out/'review_checkpoint.py')==independent['script_sha256'],'Independent replay script SHA mismatch')
require(official['checkpoint_sha256']==independent['checkpoint_sha256'],'Checkpoint identity mismatch')
require(official['env_config']['gravity']==1 and official['requested_start_frame']==0,'Wrong final gravity or start')
for name in ['pose_tracking_p1','pose_tracking_p2']:
    run=root/name/('d6_pose_seed49_p1_a' if name.endswith('p1') else 'd6_pose_seed49_p2_a')
    summary=read(run/'training_summary.json');config=read(run/'config.json')
    lines=[json.loads(s) for s in (run/'training_metrics.jsonl').read_text().splitlines()]
    require(len(lines)==summary['updates_this_run']==100,'Wrong training update count')
    require(lines[-1]['transitions']==summary['transitions'],'Training transition count mismatch')
    require(all(all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int))) for row in lines),'Nonfinite training metric')
    require(all(row['numerical_failure']==0 and row['overflow']==0 for row in lines),'Recorded training physics faults')
    require(summary['actor_max_delta']>0 and summary['critic_max_delta']>0,'Network not updated')
    report['training'].append(dict(run=name,rows=len(lines),update_start=lines[0]['update'],update_end=lines[-1]['update'],
        transitions=summary['transitions'],gpu_hours=summary['gpu_hours_this_run'],horizon=config['environment']['horizon']))
for path in sorted(p2.rglob('curriculum_evaluation.json')):
    data=read(path);windows=data['windows'];n=len(windows)
    completed=sum(w['policy']['complete'] for w in windows)
    passed=sum(w['policy']['tracking_gate_pass'] for w in windows)
    require(n==data['evaluated_windows']==len(data['attempted_starts'])==6,'Window denominator mismatch')
    require(completed==data['completed_by_policy'] and passed==data['successful_by_policy'],'Window success mismatch')
    values={key:float(np.mean([w['matched'][key] for w in windows])) for key in
            ['matched_position_rmse_improvement_mm','matched_rotation_rmse_improvement_deg']}
    for key,value in values.items():require(abs(value-data['mean_'+key])<1e-10,'Window mean mismatch')
    report['windows'].append(dict(run=path.parent.name,horizon=data['horizon'],requested=6,evaluated=n,skipped=data['skipped_windows'],
        completed=completed,tracking_pass=passed,promotion=data['completion_gate_80pct'],**values))

expected_trace_paths=[p2/'d7_pose_seed49_p2_a/e2_policy.npz']+[p2/'d7_pose_seed49_p2_a_independent'/f'{mode}.npz' for mode in ['policy','zero']]
missing=[str(p) for p in expected_trace_paths if not p.exists()]
report['missing_trace_files']=missing
if not missing:
    with np.load(expected_trace_paths[0],allow_pickle=False) as f:trace={k:f[k].copy() for k in f.files}
    count=len(trace['frame_index'])-1
    require(count==137 and np.array_equal(trace['frame_index'],np.arange(138)),'Official interval continuity/count')
    got,pos,rot=metrics(trace['actual_object_pose'][1:],trace['frame_index'][1:])
    summary=official['cases']['e2_policy'];obj=summary['observed_time_metrics']['object']
    expected={k:obj['position_mm' if k.startswith('position') else 'rotation_deg'][{'rmse':'rms','p95':'p95','max':'maximum'}[k.split('_')[1]]] for k in got}
    delta=compare(got,expected)
    require(summary['full_time_metrics'] is None and not summary['qualified_full_motion'],'Censored metrics incorrectly claim full qualification')
    require(abs(summary['reference_coverage']-137/1232)<1e-15,'Incorrect coverage fraction')
    require(np.allclose(np.diff(trace['physical_time_s']),.02,atol=1e-12,rtol=0),'Official clock discontinuity')
    report['trace_checks']['official_policy']=dict(trace_sha256=digest(expected_trace_paths[0]),intervals=count,denominator=1232,
        fraction=count/1232,duration_s=float(trace['physical_time_s'][-1]),metrics=got,max_metric_disagreement=max(delta.values()))
    for mode in ['policy','zero']:
        path=p2/'d7_pose_seed49_p2_a_independent'/f'{mode}.npz'
        with np.load(path,allow_pickle=False) as f:full={k:f[k].copy() for k in f.files}
        ids=full['frame'];summary=independent['cases'][mode]
        require(np.array_equal(ids,np.arange(1,1233)),mode+' full timeline missing intervals')
        got,pos,rot=metrics(full['object_pose'],ids)
        delta=compare(got,{k:summary['full_time_metrics'][k] for k in got})
        below=ref['object_pose_ref'][ids,2]-full['object_pose'][:,2]>.15
        away=(np.linalg.norm(full['object_pose'][:,None,:3]-full['wrist_pose'][...,:3],axis=-1)>.20).all(-1)
        drop=first_id(ids,below&away)
        require(drop==summary['first_drop_frame'],mode+' drop recomputation mismatch')
        rot_fail=sustained(ids,rot>90);pos_fail=sustained(ids,pos>100)
        collision=first_id(ids,np.maximum.reduce([full[k] for k in ['object_penetration','self_penetration','cross_penetration']])>.025)
        failure=min([v for v in [drop,rot_fail,pos_fail,collision] if v is not None],default=None)
        require(failure==summary['first_failure_frame'],mode+' task-failure recomputation mismatch')
        require(summary['physics_solves']==len(ids)*10==12320 and summary['reset_calls_during_rollout']==0
                and summary['object_write_audit'] is None,mode+' solver audit failed')
        row=dict(trace_sha256=digest(path),intervals=len(ids),full_metrics=got,first_drop=drop,first_task_failure=failure,
                 max_metric_disagreement=max(delta.values()),reported_audited_solves=summary['physics_solves'],
                 maximum_clock_error_s=float(np.max(np.abs(full['time']-ids*.02))))
        if mode=='policy':
            prefix=float(np.max(np.abs(full['object_pose'][:count]-trace['actual_object_pose'][1:])))
            require(prefix==0,'Independent and official physical policy trajectories differ in prefix')
            row['official_prefix_max_object_pose_difference']=prefix
        report['trace_checks']['independent_'+mode]=row
    with np.load(p2/'d7_pose_seed49_p2_a_independent/policy.npz',allow_pickle=False) as a, np.load(
            p2/'d7_pose_seed49_p2_a_independent/zero.npz',allow_pickle=False) as b:
        pm,_,_=metrics(a['object_pose'][:23],a['frame'][:23])
        zm,_,_=metrics(b['object_pose'][:23],b['frame'][:23])
    comparison=dict(matched_intervals=23,position_rmse_improvement_mm=zm['position_rmse_mm']-pm['position_rmse_mm'],
                    rotation_rmse_improvement_deg=zm['rotation_rmse_deg']-pm['rotation_rmse_deg'])
    for name in ['position_rmse_improvement_mm','rotation_rmse_improvement_deg']:
        require(abs(comparison[name]-official['paired_comparisons']['e2_policy']['matched_'+name])<1e-10,'Raw matched-prefix comparison mismatch')
    report['trace_checks']['matched_prefix']=comparison

for name,c in official['cases'].items():
    require(c['planned_control_intervals']==1232 and c['mid_episode_resets']==0,'Official denominator/reset mismatch '+name)
    require(not c['qualified_full_motion'] and not c['tracking_gate_pass'],'Unexpected qualified full-motion case '+name)
report['ablation_intervals']={k:official['cases'][k]['observed_control_intervals'] for k in ['e2_policy','e2_no_wrist','e2_no_fingers']}
report['perturbation_intervals']={k:official['cases'][k]['observed_control_intervals'] for k in ['e3_translation_zero','e3_translation_policy','e3_rotation_zero','e3_rotation_policy']}
report['matched_comparisons']=official['paired_comparisons']
report['video']=read(p2/'d7_pose_seed49_p2_a/videos/video_manifest.json')
video=WORKSPACE/'artifacts/bimanual_hoi_s0/v1d/reference_zero_ppo_sync_p2.mp4'
expected_video=next(x['sha256'] for x in report['video']['modes'] if x['mode']=='synchronized_main_comparison')
report['video']['local_sync_sha256']=digest(video) if video.exists() else None
require(report['video']['local_sync_sha256']==expected_video,'Synchronized video SHA mismatch')
if video.exists():
    import struct
    data=video.read_bytes()
    def boxes(start,end):
        while start+8<=end:
            size,kind=struct.unpack_from('>I4s',data,start);header=8
            if size==1:size=struct.unpack_from('>Q',data,start+8)[0];header=16
            if size==0:size=end-start
            if size<header or start+size>end:raise ValueError('Malformed MP4 box')
            yield kind,start+header,start+size
            start+=size
    def children(parent,kind):return [x for x in boxes(parent[1],parent[2]) if x[0]==kind]
    moov=next(x for x in boxes(0,len(data)) if x[0]==b'moov')
    mvhd=children(moov,b'mvhd')[0];base=mvhd[1]
    if data[base]==0:scale,duration=struct.unpack_from('>II',data,base+12)
    else:scale=struct.unpack_from('>I',data,base+20)[0];duration=struct.unpack_from('>Q',data,base+24)[0]
    tracks=[]
    for trak in children(moov,b'trak'):
        stbl=children(children(children(trak,b'mdia')[0],b'minf')[0],b'stbl')[0]
        stsz=children(stbl,b'stsz')[0]
        tracks.append(struct.unpack_from('>I',data,stsz[1]+8)[0])
    report['video']['actual_mp4_duration_s']=duration/scale
    report['video']['actual_track_sample_counts']=tracks
    require(duration/scale==24.64 and tracks==[1232],'Actual MP4 duration/frame count mismatch')
report['issues']=errors
report['evidence_consistency']='PASS' if not errors and not missing else 'INCOMPLETE' if missing else 'FAIL'
report['overall_verdict']='PARTIAL — local learned improvement; not full-motion qualification'
report['d6_verdict']='TRAINING_EXECUTED / POLICY_NOT_QUALIFIED'
report['d7_verdict']='FAIL — POLICY_NOT_QUALIFIED'
(out/'p2_evidence_review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['video','matched_comparisons']},indent=2))
raise SystemExit(0 if report['evidence_consistency']=='PASS' else 1)
