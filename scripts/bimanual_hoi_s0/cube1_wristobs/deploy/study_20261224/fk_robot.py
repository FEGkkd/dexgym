# block rotation behind the reference, signed about the axis the reference turns around: the two robot runs against failed and successful exam runs, every 0.25 s
import numpy as np,json
S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
src=open('/DATA/dexgym/wristobs/tmp/mode.py').read().split("X,Y,L")[0]; exec(src)
N=600; r=oref[np.clip(np.arange(N)-9,0,None),3:7]; R=Rot.from_quat(r)
def err(c): n=min(len(c),N); x=(R[:n].inv()*Rot.from_quat(c[:n,3:7])).as_rotvec(degrees=True); return np.concatenate([x,np.full((N-n,3),np.nan)])
sp=np.zeros((N,3)); sp[:-10]=(R[:-10].inv()*R[10:]).as_rotvec(degrees=True)*5
G=[];E=[]
for t in ('e_new1_v_41000_x2_32','e_new1_v_41000_x3_32','e_new1_v_40000_x3_32','e_new1_v_40000_x2_32','e_new1_u_43000_x2_32','e_new1_u_43000_x3_32','e_new1_s_39000_x3_32'):
    for j in json.load(open(S+t+'/stick.json')):
        h=np.load(S+t+'/'+j['name']+'/hands.npz'); e=h['err']; n=len(e); G.append(n>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60); E.append(err(h['cube']))
E,G=np.array(E),np.array(G); ro=[err(np.load(f'/DATA/dexgym/wristobs/tmp/rep2/{k}_cube.npy')) for k in 'GH']
print('t | ref speed deg/s about block axes x y long | robot G | robot H | success median | failed median (running) | size: robot G H, success 50/90, failed 50')
for t in np.arange(5.5,11.6,.25):
    i=int(t*50); f=~G&np.isfinite(E[:,i,0]); s=lambda x:np.linalg.norm(x,axis=-1); v=lambda x:' '.join('%4.0f'%a for a in x)
    print('%5.2f | %s | %s | %s | %s | %s (%d) | %3.0f %3.0f, %3.0f %3.0f, %3.0f'%(t,v(sp[i]),v(ro[0][i]),v(ro[1][i]),v(np.nanmedian(E[G,i],0)),v(np.median(E[f,i],0)),f.sum(),s(ro[0][i]),s(ro[1][i]),*np.nanpercentile(s(E[G,i]),[50,90]),np.median(s(E[f,i]))))
