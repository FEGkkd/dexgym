import ctypes as C
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from dexgym.tasks.direct.wholebody_s05.v1.rmb.teleop_native import load_profile

T="/home/ubuntu/dexgym_worktrees/teleop-sim0-study"
CFG=T+"/third_party/marvin_kinematics/config/ccs_m6_40.MvKDCfg"
P=C.POINTER(C.c_double)
ptr=lambda a: np.ascontiguousarray(a,dtype=np.float64).ctypes.data_as(P)
@dataclass
class Solution:
    q:np.ndarray
    angle:float
    pos_mm:float
    rot_deg:float
    profile_ok:bool
class Probe:
    def __init__(self,x):
        self.lib=C.CDLL(str(Path(x)/"libbranch_probe.so"))
        args={"s05_marvin_open":([C.c_char_p],C.c_void_p),
              "s05_marvin_close":([C.c_void_p],None),
              "s05_marvin_fk":([C.c_void_p,C.c_int,P,P],C.c_int),
              "s05_marvin_workspace_probe":([C.c_void_p,C.c_int,P,P],C.c_int),
              "diag_plane":([C.c_void_p,C.c_int,P,P],C.c_int),
              "diag_solve":([C.c_void_p,C.c_int,P,P,P,C.c_double,C.c_int,P],C.c_int)}
        for key,(a,b) in args.items():
            f=getattr(self.lib,key);f.argtypes=a;f.restype=b
        self.handle=self.lib.s05_marvin_open(CFG.encode())
        assert self.handle
        self.profile=load_profile(T)
        self.hard=(np.array(self.profile.lower),np.array(self.profile.upper))
        m=np.deg2rad(self.profile.joint_limit_margin_deg)
        self.soft=(np.maximum(self.hard[0]+m,self.profile.solution_lower),
                   np.minimum(self.hard[1]-m,self.profile.solution_upper))
    def fk(self,s,q):
        out=np.zeros((4,4))
        if self.lib.s05_marvin_fk(self.handle,s,ptr(q),ptr(out)):raise RuntimeError("FK failed")
        return out
    def workspace(self,s,t):
        o=np.zeros(19)
        if self.lib.s05_marvin_workspace_probe(self.handle,s,ptr(t),ptr(o)):return None
        return dict(projection_mm=o[0]*1000,radius_mm=o[1]*1000,target_radial_mm=o[2]*1000)
    def enumerate(self,s,t,seed,step_deg=5,prev_angle=None):
        d=np.array([0.,0.,1.])
        c=self.lib.diag_plane(self.handle,s,ptr(seed),ptr(d))
        if c:d[:]=[0,0,1]
        guesses=np.deg2rad(np.arange(-180.,180.,step_deg))
        if prev_angle is not None:
            guesses=np.unique(np.r_[guesses,prev_angle+np.deg2rad(np.arange(-6.,7.))])
        sol=[]
        for a,mode in [(0.0,1)]+[(float(z),0) for z in guesses]:
            o=np.zeros(7)
            rc=self.lib.diag_solve(self.handle,s,ptr(t),ptr(seed),ptr(d),a,mode,ptr(o))
            if rc or not np.isfinite(o).all() or np.any(o<self.hard[0]) or np.any(o>self.hard[1]):continue
            fk=self.fk(s,o)
            pe=np.linalg.norm(fk[:3,3]-t[:3,3])*1000
            re=np.rad2deg(Rotation.from_matrix(fk[:3,:3].T@t[:3,:3]).magnitude())
            if pe<=max(0.01,self.profile.fk_position_tolerance_m*1000) and re<=max(.01,np.rad2deg(self.profile.fk_orientation_tolerance_rad)):
                sol.append(Solution(o,a,float(pe),float(re),bool(np.all(o>=self.soft[0]) and np.all(o<=self.soft[1]))))
        return sol

