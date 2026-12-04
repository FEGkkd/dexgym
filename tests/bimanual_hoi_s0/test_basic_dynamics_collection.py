"""Replay persistence and negative controls independent of installed CUDA/Warp."""
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.collection import (
    BEHAVIORS, EVENTS, FrozenBehaviors, audit_shard, contact_labels, episode_prefix, split_ranges, windows,
    verify_datasets, file_sha, write_json,
)


def _rows(steps=4, lanes=2):
    state=torch.zeros(steps,lanes,134)
    eye=torch.eye(3).reshape(1,1,9)
    for i in (86,95,119):
        state[...,i:i+9]=eye
    state[...,0]=torch.arange(steps)[:,None]
    after=state.clone()
    after[...,0]+=1
    row = dict(x=state,x1=after,u=torch.zeros(steps,lanes,64),aux=torch.zeros(steps,lanes,24),
               sim=torch.zeros(lanes,10),issued_max_error=torch.zeros(steps,lanes),valid=torch.ones(steps,lanes,dtype=torch.bool),
               physical_substeps=torch.full((steps,lanes),10),elapsed_s=torch.full((steps,lanes),.02),
               cursor=torch.arange(steps)[:,None].expand(-1,lanes),episode_id=torch.arange(lanes).expand(steps,-1).clone())
    for k in ("done","numerical_failure","overflow","task_failure","command_infeasible","split_boundary","dropped"):
        row[k]=torch.zeros(steps,lanes,dtype=torch.bool)
    for k in ("contact_mode","behavior","distribution","contact_events"):
        row[k]=torch.zeros(steps,lanes,dtype=torch.uint8)
    row["next_cursor"]=row["cursor"]+1
    return row


def test_terminal_target_persists_and_window_ends_there():
    d=_rows()
    d["done"][1,0]=True
    d["episode_id"][2:,0]=99
    d["x"][2:,0,0]+=10
    d["x1"][2:,0,0]+=10
    report=audit_shard(d)
    assert report["valid"]==8 and report["terminal_valid"]==1
    assert windows(d,2)[:,0].tolist()==[True,False,True]
    assert windows(d,4)[:,0].tolist()==[False]


@pytest.mark.parametrize("key,value,match", [
    ("x",.002,"Unaligned"), ("aux",.1,"Unaligned"), ("episode_id",99,"Unannounced"),
    ("elapsed_s",.001,"clock"), ("elapsed_s",float("nan"),"clock"), ("physical_substeps",9,"clock"),
    ("overflow",True,"clock"), ("issued_max_error",.1,"issued-command"),
])
def test_bad_control_alignment_rejected(key,value,match):
    d=_rows()
    if d[key].ndim==3:
        d[key][1,0,0]+=value
    else:
        d[key][1,0]=value
    with pytest.raises(ValueError,match=match):
        audit_shard(d)


def test_shard_boundary_checks_and_split_isolation():
    d=_rows()
    keys=("episode_id","cursor","done","valid","x","x1","u","aux")
    prev = {k:d[k][1] for k in keys}
    new = {k:v[2:].clone() if k!="sim" else v for k,v in d.items()}
    assert audit_shard(new,prev)["valid"]==4
    new["x"][0,0,2]+=.02
    with pytest.raises(ValueError,match="Unaligned"):
        audit_shard(new,prev)
    ranges=dict(reference_sha256="a",splits={k:dict(reference_ranges=[r]) for k,r in
                zip(("train","development","qualification"),((0,10),(10,20),(25,39)))})
    assert split_ranges(ranges,"a",40)["development"]==[(10,20)]
    ranges["splits"]["qualification"]["reference_ranges"]=[(19,39)]
    with pytest.raises(ValueError,match="Overlapping"):
        split_ranges(ranges,"a",40)
    ids=[episode_prefix(s,j) for s in ("train","development","qualification") for j in range(8)]
    assert len(set(ids))==24 and max(ids)<2**63


def test_force_events_separate_loaded_release_approach_sliding_and_unknown():
    x=torch.zeros(3,134)
    before=torch.tensor([.02,.02,.01])
    after=torch.tensor([.016,.02,.01])
    load=torch.zeros(3,12);load[1,0]=1;load[2,8]=1
    prior=torch.tensor([0,2,0],dtype=torch.uint8)
    end=torch.tensor([0,1,2],dtype=torch.uint8)
    known=torch.tensor([False,True,True])
    mode, packed=contact_labels(x,before,after,load,prior,end,torch.tensor([0.,.03,.02]),known,known)
    assert mode.tolist()==[0,1,2]
    test=lambda i,label:bool(packed[i] & (1<<EVENTS.index(label)))
    assert test(0,"approach") and test(0,"no_contact") and not test(0,"establishment")
    assert test(1,"stable_left") and test(1,"release") and test(1,"sliding")
    assert test(2,"recontact") and test(2,"stable_right")


def test_frozen_random_controller_distinct_and_reproducible():
    n=8;obs=torch.randn(n,757);teacher=torch.ones(n,52);episode=torch.arange(n)
    chooser=FrozenBehaviors(n,"cpu",492,[0,0,0,0,0,1],actor_seed=115)
    control=chooser(teacher,obs,episode)
    assert (control.abs()<=.85).all() and (chooser.kind==BEHAVIORS.index("frozen_random_actor")).all()
    torch.testing.assert_close(control, chooser(teacher*3,obs,episode))
    copy=FrozenBehaviors(n,"cpu",492,[0,0,0,0,0,1],actor_seed=115)
    torch.testing.assert_close(control,copy(teacher,obs,episode))


def test_disk_audit_hashes_and_run_namespace(tmp_path):
    data = _rows()
    prefix = episode_prefix('train', 7)
    data['episode_id'] += prefix
    folder = tmp_path / 'capture'
    folder.mkdir()
    path = folder / 'shard_00000.pt'
    torch.save(dict(data=data, split='train', run_id=7, first_tick=0), path)
    write_json(folder/'replay_audit.json', dict(valid=8))
    manifest = dict(status='PASS',audit='replay_audit.json',audit_sha256=file_sha(folder/'replay_audit.json'),
                    reference_sha256='one',scene_sha256='two',teacher_sha256='three',split_manifest_sha256='four',
                    split='train',run_id=7,episode_prefix=prefix,reference_ranges=[[0,8]],num_envs=2,
                    split_ranges=dict(train=[[0,8]],development=[[8,16]],qualification=[[16,24]]),
                    controls_requested_per_lane=4,valid_transitions=8,shards=[dict(file=path.name,sha256=file_sha(path),
                    first_tick=0,steps=4,valid=8)])
    write_json(folder/'manifest.json',manifest)
    assert verify_datasets([folder])['valid_transitions'] == 8
    with pytest.raises(ValueError,match='Duplicate'):
        verify_datasets([folder,folder])
    write_json(folder/'manifest.json',dict(manifest,reference_ranges=[[0,24]]))
    with pytest.raises(ValueError,match='registered reference partition'):
        verify_datasets([folder])
    write_json(folder/'manifest.json',manifest)
    with path.open('ab') as stream:
        stream.write(b'altered')
    with pytest.raises(ValueError,match='SHA-256'):
        verify_datasets([folder])

