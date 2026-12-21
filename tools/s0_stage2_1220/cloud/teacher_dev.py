"""Pure Teacher replay of the actual L4 dev jobs; no camera inputs or state changes to the run."""
import json, os
from pathlib import Path
if __name__ == '__main__':
    import torch,numpy as np
    from scipy.spatial.transform import Rotation
    from pool import Pool
    import simcore as sc
    from l4_common import GT_SHA, sha
    from l4_dagger import dev_score,grouped
    torch.set_num_threads(1)
    root=Path(os.environ['OUT'])
    cases=json.loads((root/'dev_jobs.json').read_text())
    data=json.loads((root/'config.json').read_text())
    assert data['teacher_sha256']==GT_SHA==sha(sc.TEACHER) and data['friction']==.22
    assert len(cases)==24 and all(j['domain'][0]==1 and not j['record'] for j in cases)
    jobs=[dict(j,beta=1.) for j in cases]
    p=Pool(4,6)
    try:
        result,frames,elapsed=p.run(jobs,None)
    finally:
        p.close()
    assert all(not s['steps'] or s['teacher_frac']==1. for s in result)
    ref=sc.scene()[2]
    poses={}
    for j in cases:
        if 'pose' in j:
            v=ref.object_pose_ref[j['frame']]
            q=np.array(j['pose'])
            poses[j['id']]=dict(delta_mm=((q[:3]-v[:3])*1000).tolist(),
                norm_mm=float(np.linalg.norm(q[:3]-v[:3])*1000),
                angle_deg=float((Rotation.from_quat(q[3:])*Rotation.from_quat(v[3:]).inv()).magnitude()*180/np.pi))
    d=dict(teacher=data['teacher'],sha256=GT_SHA,friction=data['friction'],source=sha(root/'dev_jobs.json'),
           initial=poses,summary=dict(dev=dev_score(result),dev_by_profile=grouped(jobs,result)),cases=result)
    with (Path(os.environ['S'])/'eval'/'gt16.dev.json').open('x') as f:
        json.dump(d,f,allow_nan=False)
    print(d['summary'],poses[9000004],[(s['id'],s['reason'],s['steps']) for s in result if not s['complete']])
