"""Optional offline teleop Plant factory. No ROS, no controller actions and no connection to a robot."""
import os,json,importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def make_plant(teleop=Path.home()/'teleop_ws'):
    import yaml
    rp=teleop/'tools/policy_action_replay/replay_policy_actions.py'
    spec=importlib.util.spec_from_file_location('lab_replay_tool',rp)
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    baseline=teleop/'artifacts/cube1_response_v1'
    cfg=yaml.safe_load((baseline/'sim_cube1_hand22.yaml').read_text())['whole_body_mujoco_driver']['ros__parameters']
    cfg['model_path']=str(HERE/'lab.xml')
    response=json.loads((baseline/'response_alignment.json').read_text())
    plant=replay.Plant(HERE/'lab.xml',cfg,response,0.)
    assert plant.m.nq==61 and plant.m.nu==54 and plant.m.joint('cube1_free').qposadr[0]==54
    assert len(plant.hand_qpos)==40 and len(plant.arm_qpos)==14
    assert plant.gain_mismatch is not None and plant.gain_mismatch<1e-8,plant.gain_mismatch
    plant.reset(plant.home_arm,plant.home_hand)
    return plant
if __name__=='__main__':
    p=make_plant()
    print('Loaded teleop Plant, home wrist xyz:',p.d.xpos[p.wrist_ids])
    print('Gain mismatch:',p.gain_mismatch)
