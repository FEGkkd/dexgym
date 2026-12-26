"""Isolated Stage 1 launcher. CPU/GPU simulation only. Does not touch any other run."""
import sys,runpy,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dexgym.tasks.direct.bimanual_hoi_s0.reference import cube1
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import cube1_online
CLIP='cc4365b8/000152_002709'
PINS=('e1e2d65d0772e12daf350ec1d7ab5b17d0bbe94f0f046f4de05eb1e59dc8ce72',
      '830ac92875bcf2bf1320f2a52e4b72991791e3f7f2b87fc46d086aa288b711b3',4290)
if cube1.V3ABD_CLIPS.setdefault(CLIP,PINS)!=PINS:raise ValueError('pin mismatch')
base=cube1.load_cube1_reference
def checked(root,model,clip_id=None,window=None):
 if clip_id!=CLIP or list(window or [])!=[4,809] or cube1.time_stretch()!=1.:
  raise ValueError('expected unmodified V3ABD window [4,809] inclusive, no other time scaling')
 ref,audit=base(root,model,clip_id,window)
 if audit['library_schema']!=cube1.V3ABD_SCHEMA or ref.num_states!=806 or audit['source_frame_range']!=[154,635]:
  raise ValueError(audit)
 if profile=='raw':return ref,audit
 from clocked import build
 return build(ref,audit,model,profile)
cube1.load_cube1_reference=cube1_online.load_cube1_reference=checked
if __name__=='__main__':
 mode=sys.argv.pop(1)
 profile=sys.argv.pop(1)
 if mode=='qualify':cube1_online.main()
 elif mode=='train':
  from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
  v1g_train.main()
 elif mode=='evaluate':
  from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import cube1_eval_watch
  # The robustness suites run on the same clocked profile through this launcher.
  cube1_eval_watch.ROBUSTNESS_ENTRY=[str(Path(__file__).resolve()),'robustness',profile]
  cube1_eval_watch.main()
 elif mode=='robustness':
  from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import cube1_robustness
  cube1_robustness.main()
 else:raise ValueError(mode)
