import numpy as np
z=np.load("deep20.npz",allow_pickle=True); e=z["ea"][0]; a=np.linalg.norm(e[:,3:],axis=1); m=np.linalg.norm(e[:,:3],axis=1); ok=~np.isnan(a); a=a[ok]; m=m[ok]
print("t:deg/mm"," ".join("%.1f:%.0f/%.0f"%(k*.02,a[k],m[k]) for k in range(100,len(a),25)),"| end %.1f s %.1f deg %.1f mm"%(len(a)*.02,a[-1],m[-1])); o=a>30; ed=np.flatnonzero(np.diff(np.r_[0,o.astype(int),0])).reshape(-1,2); print("over 30 deg:",[(float(round(i*.02,2)),float(round(j*.02,2)),int(round(float(a[i:j].max())))) for i,j in ed])
