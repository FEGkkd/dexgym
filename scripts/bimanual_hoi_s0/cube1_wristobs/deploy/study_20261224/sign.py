import sys; src=open('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch.py').read(); sys.argv=['x','20261224T130614','7.7,7.8,0.05']
exec(src.split("print('fingers'")[0]); z=np.load('/tmp/claude-1000/s/019176107356/scratchpad/ma/simarm.npz'); W4=b['world_from_reference'].astype(float)
for sg in (1,0,-1):
    D=[];FO=[]
    for i in range(6):
        if f'a{i}' not in z: continue
        for k in range(20,len(z[f'c{i}']),20):
            d.qpos[adr]=np.r_[z[f'a{i}'][k],z[f'h{i}'][k,40:]+np.radians(z[f'z{i}'])]; c=z[f'c{i}'][k]; R=W4[:3,:3]@Rot.from_quat(c[3:7]).as_matrix(); d.qpos[cq:cq+3]=W4[:3,:3]@c[:3]+W4[:3,3]; y=np.zeros(4); mj.mju_mat2Quat(y,R.ravel()); d.qpos[cq+3:cq+7]=y; mj.mj_kinematics(m,d); row=[]
            for f,G in enumerate(F):
                keep=d.geom_xpos[G].copy(); d.geom_xpos[G]=keep+sg*z[f'm{i}'][f//5]/1000; row.append(1e3*min(mj.mj_geomDistance(m,d,g,h,.08,None) for g in G for h in cg)); d.geom_xpos[G]=keep
            D.append(row); FO.append(z[f'f{i}'][k,:10])
    D=np.array(D); FO=np.array(FO); print('hands at believed place %+d x arm_mm: overlap over 3 mm %.1f %%, mean excess %.2f mm, fingers with force over .5 N farther than 1.5 mm: %.0f %%'%(sg,100*(D<-3).mean(),np.maximum(0,-D-2).mean(),100*(D[FO>.5]>1.5).mean()))
