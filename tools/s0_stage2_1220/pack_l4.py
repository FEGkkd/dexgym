"""Build a relocatable, allow-listed Stage 2 archive on Ubuntu. No upload or training."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
S1=HERE.parent/'s0_fixed_1219'
GT=ROOT/'worktrees/cube1-gt'
LIB=Path.home()/'hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211'
CAM=HERE.parent/'s0_d435_1218'
R8=S1/'runs/S1-D_s1000_r8/rounds/r08.student.pt'
TEACHER=GT/'artifacts/cube1_gt/runs/gt16/checkpoint_53000.actor.pt'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def build(target):
    def add(p,rel=None):
        path=target/(p.relative_to(ROOT) if rel is None else rel)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,path)
        if path.suffix=='.sh':path.chmod(0o755)
    for name in ('run_l4.sh','l4_entry.py','l4_common.py','l4_cpu.py','l4_collect.py','l4_train.py',
                 'l4_dagger.py','l4_probe.py','check_l4.py','timing.py','projector.py','observer.py',
                 'checks/surfaces.npz','checks/nominal.npz'):
        add(HERE/name)
    for name in ('simcore.py','jobs.py','pool.py','train.py','dagger.py','model.py','gpusim.py','dev_cases.json'):
        add(S1/name)
    # Only the packaged copy is redirected. Do not modify the original harness.
    sc=target/S1.relative_to(ROOT)/'simcore.py'
    src=sc.read_text()
    old="G = Path('/home/ubuntu/dexgym/worktrees/cube1-gt')"
    if src.count(old)!=1: raise ValueError('review Stage 1 runtime path change')
    sc.write_text(src.replace(old,"G = Path(__file__).resolve().parents[2] / 'worktrees/cube1-gt'"))
    add(R8)
    add(TEACHER)
    for n in ['d435.json','timing_normal.npz','timing_load.npz','timing_busy.npz']: add(CAM/n)
    add(GT/'scripts/bimanual_hoi_s0/cube1_gt/gt_suite.py')
    src=GT/'source/dexgym'
    for name in ('__init__.py','tasks/__init__.py','tasks/direct/__init__.py','algorithms/__init__.py'):
        if (src/name).is_file():add(src/name)
    task=src/'tasks/direct/bimanual_hoi_s0'
    for folder in (task,src/'algorithms/supermimic'):
        for p in sorted(folder.rglob('*.py')): add(p)
    for n in ('cube1_physics.json','cube1_response_20261112.json','cube1.stl','provenance.json'):
        add(task/'assets'/n)
    generated=src/'assets/marvin_wuji/hand2_2/generated'
    add(generated/'dual_arm_marvin.xml')
    for p in sorted((generated/'meshes').iterdir()):
        if p.suffix.lower()=='.stl':add(p)
    add(ROOT/'worktrees/cube1-single-traj/artifacts/cube1_v3/response_v1/qualified/rsi_qualification.json','rsi_qualification.json')
    clip='trajectories/cubedual_batch_20261203/3456ebf3/002030_002401/'
    for n in ('manifest.json','assets/block_50x50x100mm/asset.json',clip+'human_motion_50hz.npz',clip+'robot_reference_50hz.npz'):
        add(LIB/n,'library_v3abd/'+n)
    add(HERE/'l4-requirements.txt','requirements.txt')
    add(HERE/'L4_PREP.md','README.md')
    (target/'L4_BUNDLE').write_text('S0-L4 R8 gt16-53000\n')
    files=sorted(p for p in target.rglob('*') if p.is_file())
    (target/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(target)}\n' for p in files))
    return len(files)


def main():
    dist=HERE/'dist'
    dist.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=dist/f's0_l4_{stamp}.tar.gz'
    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        target=Path(tmp)/'s0_l4'
        count=build(target)
        for p in target.rglob('*.py'): compile(p.read_bytes(),str(p),'exec')
        with tarfile.open(out,'x:gz',compresslevel=1) as tar:
            tar.add(target,arcname='s0_l4')
    digest=sha(out)
    out.with_name(out.name+'.sha256').write_text(f'{digest}  {out.name}\n')
    print(json.dumps(dict(bundle=out.name,bytes=out.stat().st_size,sha256=digest,files=count)))


if __name__=='__main__': main()
