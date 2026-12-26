# panel.py demo|ref|sim|robot: one panel, 1280x720, 50 pictures per second, one per control of the policy (k = 0..713, 14.28 s, real time)
import sys,subprocess,io,numpy as np; from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/video'); from scene import *
n=sys.argv[1]; WIN=(346,158,368,207); DWIN=(173,133,1670,939.4); S=V+'/../../code/artifacts/cube_new1/sim2sim/e_new1_h1_41000_x1_32/r2_corr_34/'
F=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',s); big,small=F(42),F(32)
if n in('ref','sim'): A=Scene(WIN,hands_only=n=='ref')
if n=='sim': tr=np.load(S+'truth.npy'); ar=np.load(S+'arms.npy'); er=np.load(S+'hands.npz')['err']
if n=='robot': o=P['o']; o=o[o[:,1]>0]
name=dict(demo='人的示范（原始 RGB）',ref='参考轨迹',sim='仿真（sim2sim）',robot='实机 16:47')[n]; cache={}
def load(p,box):
    if p not in cache: cache.clear(); cache[p]=Image.open(p).convert('RGB').resize((1280,720),Image.LANCZOS,box=(box[0],box[1],box[0]+box[2],box[1]+box[3]))
    return cache[p].copy()
def text(d,xy,s,f,right=False):
    w=d.textlength(s,font=f); h=f.size; x=xy[0]-w if right else xy[0]; d.rectangle((x-12,xy[1]-8,x+w+12,xy[1]+h+10),fill=(0,0,0,165)); d.text((x,xy[1]),s,font=f,fill=(255,255,255,255))
out=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','50','-i','-','-c:v','libx264','-threads','4','-preset','medium','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',f'{V}/new1_{n}.mp4'],stdin=subprocess.PIPE)
for k in range(714):
    t=k/50; line=None
    if n=='demo': im=load(f"{V}/src/streams/rgb/{P['pick'][k]:06d}.jpg",DWIN); line='参考里改过的起始段，画面停在第一帧' if P['early'][k] else '按参考的速度放慢 1.5 倍'
    elif n=='robot': i=int(np.argmin(abs(P['tp']-t))); im=load(f'{V}/rob/{i:04d}.jpg',WIN); e=o[int(np.argmin(abs(o[:,0]-t)))]; line=f'方块误差 {e[3]:.0f}°'
    elif n=='ref': f=P['ref'][k]; im=Image.fromarray(A.draw(None,B['q_ref'][f],B['wrist_ref'][f],B['object_ref'][f]))
    else: y=tr[k]; im=Image.fromarray(A.draw(ar[5*k+4,14:],y[:40],y[40:54].reshape(2,7),y[54:61])); line=f'方块误差 {er[k,1]:.0f}°'
    d=ImageDraw.Draw(im,'RGBA'); text(d,(28,22),name,big); text(d,(1252,22),f'{t:4.1f} 秒',big,True)
    if line: text(d,(28,650),line,small)
    out.stdin.write(im.tobytes())
out.stdin.close(); print(n,'done',out.wait())
