import json

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.collection import EVENTS, episode_prefix
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.coverage import coverage
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.dataset import digest


def seal(parent, split, lo, corrupt=None):
    root = parent / split
    root.mkdir()
    shape = (5,2)
    prefix = episode_prefix(split,77)
    valid = torch.ones(shape,dtype=torch.bool)
    valid[2,0] = False
    done = torch.zeros_like(valid)
    done[1,0] = done[4,1] = True
    ids = torch.arange(2).expand(shape).clone() + prefix
    ids[2:,0] += 2
    cursor = lo + torch.arange(5)[:,None].expand(shape).clone()
    cursor[2:,0] -= 2
    behavior = torch.tensor([[0,5],[0,5],[2,5],[2,5],[2,5]],dtype=torch.uint8)
    interval = torch.tensor([[1,0],[3,2],[0,2],[0,2],[2,1]],dtype=torch.uint8)
    end = interval.clone()
    end[1,0] = 2
    known = torch.tensor([[0,0],[1,1],[0,1],[0,1],[1,0]],dtype=torch.bool)
    label = valid.clone()
    label[3,1] = False
    source = torch.cat([torch.zeros((1,2),dtype=torch.uint8),end[:-1]])
    events = torch.zeros(shape,dtype=torch.int16)
    events[1,0] = 1 << EVENTS.index("release")
    events[1,1] = 1 << EVENTS.index("establishment")
    events[2:4,1] = 1 << EVENTS.index("sliding")  # second endpoint measurement unavailable
    events[4,1] = 1 << EVENTS.index("establishment")  # unknown source, ineligible
    u = torch.zeros((*shape,64))
    u[...,:20] = torch.arange(5)[:,None,None]*.002
    u[...,46:64] = torch.eye(3).flatten().repeat(2)
    aux = u[...,40:].clone()
    u[...,43] += .001
    data = dict(valid=valid,done=done,episode_id=ids,cursor=cursor,next_cursor=cursor+1,behavior=behavior,
            distribution=torch.where(behavior==0,0,torch.where(behavior==2,1,2)).byte(),
            contact_mode=interval,end_contact_mode=end,current_contact_known=known,current_contact_mode=source,
            contact_label_valid=label,contact_events=events,physical_substeps=torch.full(shape,10,dtype=torch.int16),
            u=u,aux=aux,hand_peak_normal_n=torch.ones((*shape,2)))
    for name in ("numerical_failure","overflow","task_failure","command_infeasible","split_boundary","dropped"):
        data[name] = torch.zeros_like(valid)
    data["numerical_failure"][2,0] = True
    if corrupt:
        corrupt(data)
    entries = []
    for first,last in ((0,3),(3,5)):
        path = root/f"{first}.pt"
        torch.save(dict(data={k:v[first:last] for k,v in data.items()},split=split,run_id=77,first_tick=first),path)
        entries.append(dict(file=path.name,sha256=digest(path),first_tick=first,steps=last-first,
                            valid=int(valid[first:last].sum())))
    meta=dict(status="PASS",split=split,run_id=77,reference_ranges=[[lo,lo+20]],num_envs=2,valid_transitions=9,
              attempted_controls=10,reference_sha256="R",scene_sha256="S",teacher_sha256="T",split_manifest_sha256="M",
              window_counts={"1":9,"2":6,"4":2},shards=entries)
    (root/"manifest.json").write_text(json.dumps(meta),encoding="utf8")
    return root


def test_full_contact_source_masks_and_distinct_windows(tmp_path):
    train = seal(tmp_path,"train",0)
    dev = seal(tmp_path,"development",20)
    report = coverage([train,dev],verify_hashes=True)
    assert report["totals"]["valid_training_transitions"]==9
    assert report["totals"]["valid_transitions_all_splits"]==18
    a = report["splits"]["train"]
    n = a["accounting"]
    assert n["unique_observed_episodes"]==n["unique_episodes_with_valid_transitions"]==3
    assert n["attempted_controls"]==10 and n["solver_substeps"]==100 and n["terminal_valid_transitions"]==2
    assert n["valid_endpoint_contact_labels"] == 8
    assert a["distinct_full_windows"]=={"1":9,"2":6,"4":2,"8":0,"16":0,"32":0}
    assert a["events"]["sliding"]==a["events"]["release"]==a["events"]["establishment"]==1
    assert a["event_denominators"]["sliding"]==8 and a["event_denominators"]["release"]==4
    assert a["physical_episode_starts"]["structured_pulse"]["attempted"]==1
    assert sum(a["physical_episode_starts"]["structured_pulse"]["first_valid_interval_mode"].values())==0
    assert a["valid_source_to_end_controls"]["frozen_random_actor"]["right"]["unknown"]==1
    row = a["behavior_by_interval_mode"]["ppo6000"]["both"]
    assert row["events"]["release"]==1 and row["active_command_sides"]["both"]==1
    assert row["issued_command_excitation"]["left_finger_rms_rad"]["mean"]==pytest.approx(.002)
    assert row["issued_command_excitation"]["right_wrist_translation_m"]["mean"]==pytest.approx(.001)
    assert row["interval_peak_normal_force_N"]["left"]["mean"]==1.


def test_duplicate_overlap_and_altered_bytes(tmp_path):
    train = seal(tmp_path,"train",0)
    with pytest.raises(ValueError,match="repeated"):
        coverage([train,train])
    with pytest.raises(ValueError,match="overlapping"):
        coverage([train, seal(tmp_path,"qualification",10)])
    with (train/"0.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError,match="SHA-256"):
        coverage([train],verify_hashes=True)


def test_pre_reset_source_and_missing_episode_advance_rejected(tmp_path):
    def mark_source(d):
        d["current_contact_known"][2,0] = True
    with pytest.raises(ValueError,match="RSI source"):
        coverage([seal(tmp_path,"train",0,corrupt=mark_source)])

    def reuse_episode(d):
        d["episode_id"][2:,0] -= 2
    with pytest.raises(ValueError,match="episode identity"):
        coverage([seal(tmp_path,"development",20,corrupt=reuse_episode)])


def test_registered_rsi_bank_and_sealed_episode_receipt(tmp_path):
    path = seal(tmp_path,"train",0)
    manifest_path = path/"manifest.json"
    meta = json.loads(manifest_path.read_text(encoding="utf8"))
    meta["start_ids"] = [0]
    audit_path = path/"audit.json"
    audit_path.write_text(json.dumps({"physical_episodes":3,"solver_substeps":100}),encoding="utf8")
    meta.update(audit=audit_path.name,audit_sha256=digest(audit_path))
    manifest_path.write_text(json.dumps(meta),encoding="utf8")
    assert coverage([path])["runs"][0]["registered_rsi_starts"] == [0]
    meta["start_ids"] = [1]
    manifest_path.write_text(json.dumps(meta),encoding="utf8")
    with pytest.raises(ValueError,match="RSI bank"):
        coverage([path])
    audit_path.write_text(json.dumps({"physical_episodes":4}),encoding="utf8")
    meta["audit_sha256"] = digest(audit_path)
    manifest_path.write_text(json.dumps(meta),encoding="utf8")
    with pytest.raises(ValueError,match="physical_episodes"):
        coverage([path])
