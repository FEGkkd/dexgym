"""Independent audit of the 757D pose-only policy contract on untouched source."""
import argparse
import ast
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import fields, replace
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from review_cpu import REPO, OUT, mdp
import numpy as np
import pytest
import torch

p=argparse.ArgumentParser();p.add_argument('--label',default='no_contact_policy_review');args=p.parse_args()
os.chdir(REPO)
source=REPO/'source/dexgym/tasks/direct/bimanual_hoi_s0'
files=['mdp.py','env.py','ppo_train.py','sim_batch.py','ppo_evaluate.py']
hashes={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files}
cases={}

def fixture(n):
    q=torch.zeros(n,40,dtype=torch.float64)
    wrist=q.new_zeros(n,2,7);wrist[...,6]=1;wrist[:,0,0]=-.1;wrist[:,1,0]=.1
    obj=q.new_zeros(n,7);obj[:,2]=.5;obj[:,6]=1
    points=wrist[...,:3].unsqueeze(-2).expand(n,2,21,3).clone()
    state=mdp.TrackingState(q,q.clone(),wrist,q.new_zeros(n,2,6),obj,q.new_zeros(n,6),points,q.new_zeros(n,2,6))
    goal=mdp.TrackingGoal(q.clone(),wrist.clone(),obj.clone(),state.object_twist.clone(),points.clone())
    flags=torch.zeros(n,dtype=torch.bool)
    contact=mdp.ContactSummary(q.new_zeros(n,2,6),q.new_zeros(n,2,6),q.new_zeros(n),q.new_zeros(n),q.new_zeros(n),flags,flags.clone())
    return state,goal,contact

s,g,c=fixture(1);h=mdp.reset_history(s);gravity=torch.tensor([0.,0.,-9.81],dtype=torch.float64)
obs=mdp.observation(s,g,h,gravity)
new_dist=torch.arange(1,13,dtype=torch.float64).reshape(1,2,6)*.001
changed=mdp.observation(replace(s,surface_distance=new_dist),g,h,gravity)
indices=torch.nonzero((changed-obs)[0]).flatten().tolist()
cases['757_dim_geometry_only']=dict(status='PASS' if obs.shape==(1,757) and indices==list(range(152,164)) else 'FAIL',
    dimensions=list(obs.shape),changed_geometry_columns=indices,goal_fields=[f.name for f in fields(g)],
    observation_groups=list(mdp.OBSERVATION_GROUPS))

# Execute the exact env reference-copy comprehension and goal builder with poisoned contact attributes.
tree=ast.parse((source/'env.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrackingEnv')
initializer=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
copy=next(n for n in initializer.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='ref' for t in n.targets))
goal_fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_goal')
read_keys=[]
reference_values=dict(q_ref=s.finger_q.numpy(),qd_ref=s.finger_qd.numpy(),wrist_pose_ref=s.wrist_pose.numpy(),
    wrist_twist_ref=s.wrist_twist.numpy(),object_pose_ref=s.object_pose.numpy(),object_twist_ref=s.object_twist.numpy(),
    hand_points_ref=s.hand_points.numpy())
class PoisonReference:
    def __getattr__(self,name):
        read_keys.append(name)
        if name in ['contact_mask','contact_valid']:raise AssertionError('Reference contact labels reached policy path')
        return reference_values[name]
self=SimpleNamespace(reference=PoisonReference(),device=torch.device('cpu'))
ns=dict(self=self,torch=torch,np=np,TrackingGoal=mdp.TrackingGoal)
exec(compile(ast.Module(body=[copy,goal_fn],type_ignores=[]),str(source/'env.py'),'exec'),ns)
built=ns['_goal'](self,torch.tensor([0]))
state32=replace(s,**{f.name:getattr(s,f.name).float() for f in fields(s)})
copied=mdp.observation(state32,built,mdp.reset_history(state32),gravity.float())
cases['reference_labels_isolated']=dict(status='PASS' if not {'contact_mask','contact_valid'}&set(read_keys)
    and list(self.ref)==list(reference_values) and copied.shape==(1,757) else 'FAIL',reference_fields_read=read_keys,
    goal_fields=[f.name for f in fields(built)],poisoned_contact_attribute_accesses=0)

raw=torch.zeros(1,52,dtype=torch.float64)
decoded=mdp.decode_action(raw,g,h,torch.full((40,),-2.),torch.full((40,),2.))
baseline=mdp.reward(s,g,c,decoded,h)
errors=[]
for depth in [0.,.002,.01,.024,.03]:
    for force in [0.,.049,.051,80.,1000000.]:
        physical=replace(c,fraction=torch.ones_like(c.fraction),peak_normal_force=torch.full_like(c.peak_normal_force,force),
            object_penetration=torch.full_like(c.object_penetration,depth),self_penetration=torch.full_like(c.self_penetration,depth),
            cross_penetration=torch.full_like(c.cross_penetration,depth))
        varied=replace(s,surface_distance=new_dist*(-1000 if force==0 else 1000))
        reward=mdp.reward(varied,g,physical,decoded,h)
        errors.append(float((reward.total-baseline.total).abs().max()))
cases['no_contact_reward_or_penalty']=dict(status='PASS' if max(errors)==0 and set(baseline.regularizers)==
    {'action_rate','action_acceleration','wrist_residual','finger_boundary'} else 'FAIL',trials=len(errors),maximum_reward_change=max(errors),
    remaining_regularizers=list(baseline.regularizers),reward_fields=[f.name for f in fields(baseline)],
    positive_weights=dict(object=mdp.RewardConfig().object_weight,hand=mdp.RewardConfig().hand_weight))

fault_rows=[]
for field in ['fraction','peak_normal_force','object_penetration','self_penetration','cross_penetration']:
    for value in [float('nan'),float('inf')]:
        contact=replace(c,**{field:torch.full_like(getattr(c,field),value)})
        t=mdp.advance(mdp.reset_progress(torch.tensor([0])),s,g,contact,50)
        r=mdp.reward(s,g,contact,decoded,h)
        fault_rows.append(bool(t.failure[0] and t.numerical_failure[0] and r.total[0]==0))
for field in ['overflow','solver_failure']:
    contact=replace(c,**{field:torch.ones_like(getattr(c,field))})
    t=mdp.advance(mdp.reset_progress(torch.tensor([0])),s,g,contact,50)
    fault_rows.append(bool(t.failure[0] and t.numerical_failure[0]))
collision=mdp.advance(mdp.reset_progress(torch.tensor([0])),s,g,replace(c,object_penetration=torch.tensor([.026])),50)
cases['physical_contact_safety_retained']=dict(status='PASS' if all(fault_rows) and bool(collision.failure[0]) else 'FAIL',
    numerical_fault_cases=len(fault_rows),detected=sum(fault_rows),abnormal_penetration_26mm_terminates=bool(collision.failure[0]))

train=ast.parse((source/'ppo_train.py').read_text())
functions={n.name:n for n in train.body if isinstance(n,ast.FunctionDef)}
constants={n.targets[0].id:ast.literal_eval(n.value) for n in train.body if isinstance(n,ast.Assign)
           and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['TASK_ID','POLICY_CONTRACT']}
groups=next(n.value for n in functions['make_models'].body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='groups')
groups=ast.literal_eval(groups)
model_calls=[n for n in ast.walk(functions['make_models']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='MLPModel']
branches=[ast.literal_eval(c.args[2]) for c in model_calls]
cases['actor_critic_same_feature_source']=dict(status='PASS' if groups=={'actor':['policy'],'critic':['policy']}
    and sorted(branches)==['actor','critic'] else 'FAIL',groups=groups,network_branches=branches,
    evidence_type='source AST routing; installed RSL network forward not available in local CPU runtime')
ns=dict(torch=torch,**constants)
exec(compile(ast.Module(body=[functions['_check_policy_contract'],functions['load_checkpoint_models']],type_ignores=[]),
             str(source/'ppo_train.py'),'exec'),ns)
rejections=[]
with tempfile.TemporaryDirectory(dir=OUT,prefix='checkpoint_contract_') as tmp:
    for version in [None,'v1d_contact_781','v1d_pose_tracking_729']:
        payload=dict(task_id=constants['TASK_ID'])
        if version is not None:payload['policy_contract']=version
        path=Path(tmp)/'old.pt';torch.save(payload,path)
        try:ns['load_checkpoint_models'](path,'cpu')
        except ValueError as e:rejections.append(dict(contract=version,error=str(e)))
    ns['_check_policy_contract'](dict(task_id=constants['TASK_ID'],policy_contract=constants['POLICY_CONTRACT']))
resume_guard=any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_check_policy_contract'
                 for n in ast.walk(functions['train']))
cases['legacy_checkpoint_rejection']=dict(status='PASS' if len(rejections)==3 and resume_guard else 'FAIL',
    old_artifacts_rejected=rejections,active_contract=constants['POLICY_CONTRACT'],resume_calls_same_guard=resume_guard,
    evidence_type='actual torch.save/load through untouched loader prefix; current checkpoint network load not exercised locally')

class Counts:
    def __init__(self):self.passed=self.failed=self.skipped=0
    def pytest_runtest_logreport(self,report):
        if report.when=='call':
            self.passed+=int(report.passed);self.failed+=int(report.failed);self.skipped+=int(report.skipped)
counts=Counts();log=io.StringIO()
with redirect_stdout(log),redirect_stderr(log):
    code=pytest.main([str(REPO/'tests/bimanual_hoi_s0'/f) for f in ['test_v1d_mdp.py','test_v1d_reference.py','test_remote_control_asset.py']]
                     +['-q','--tb=short','-p','no:cacheprovider'],plugins=[counts])
(OUT/(args.label+'_pytest.log')).write_text(log.getvalue())
unchanged=hashes=={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files}
report=dict(status='PASS' if not code and unchanged and all(c['status']=='PASS' for c in cases.values()) else 'FAIL',
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=hashes,source_stable=unchanged,
    command=sys.argv,versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__),
    pytest=dict(exit=int(code),passed=counts.passed,failed=counts.failed,skipped=counts.skipped),cases=cases,
    actual_gpu_execution=False,final_policy_qualification='NOT_ASSESSED_IN_THIS_NARROW_REVIEW')
(OUT/(args.label+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print(log.getvalue());print(json.dumps(report,indent=2))
raise SystemExit(0 if report['status']=='PASS' else 1)
