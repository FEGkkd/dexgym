import numpy as np
z=np.load("L_join.npz"); m=int(z["m"])
for i,n in enumerate(z["names"]):
    r=z["rec"][i*m:i*m+m]; al=r[...,-1]>0; rot=np.where(al,np.linalg.norm(r[...,:3],axis=-1),180.); print("%-34s lag>30 deg at 5.5 s %3d, stuck at 5.8 %3d | still >30 at 6.5: %3d"%(n,((rot[:,55]>30)&(rot[:,58]<=60)).sum(),(rot[:,58]>60).sum(),(rot[:,65]>30).sum()))
