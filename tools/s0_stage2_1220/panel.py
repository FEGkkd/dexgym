"""Quantitative plot of camera-space samples from the inspected nominal rollout."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np, torch, json
from timing import make_clock,sample_window
from projector import ROOT,D435
from compare import reference,iou
def font(px,bold):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',int(px*2),index=2)
canvas=Image.new('RGB',(2640,2072),'#f5f7fa')
pen=ImageDraw.Draw(canvas)
def text(x,y,s,size=16,c='#243752',bold=False,anchor='lt'):
    pen.text((round(x*2),round(y*2)),s,font=font(size,bold),fill=c,anchor=anchor)
def rect(x,y,w,h,color,r=0):
    pen.rounded_rectangle((2*x,2*y,2*(x+w),2*(y+h)),r*2,fill=color)
def dots(tx,ty,uv,colors,r=1.2):
    ox,oy=tx*2,ty*2
    for (u,v),col in zip(uv,colors):
        x=ox+(u-463)*1.18
        y=oy+(v-263)*1.18
        if abs(x-ox)>268 or abs(y-oy)>202:continue
        pen.ellipse((x-r*2,y-r*2,x+r*2,y+r*2),fill=tuple(map(int,col)))
def main():
    cam=D435()
    z=np.load(ROOT/'checks/nominal.npz')
    g,o=[torch.from_numpy(z[k]) for k in ('geo','obj')]
    refroot=ROOT/'checks/ref'
    frames=json.loads((refroot/'frames.json').read_text())['k']
    pat=np.array([[0]])
    while len(pat)<16:pat=np.block([[4*pat,4*pat+2],[4*pat+3,4*pat+1]])
    y,x=np.mgrid[0:480,0:848]
    cam.native_priority=(pat[y%16,x%16]+np.random.default_rng(7).random(x.shape)).ravel()
    ks=[min(frames,key=lambda k:abs(z['cursor'][k]-j)) for j in (0,250,490)]
    text(40,29,'S0    /    STAGE 2     •     D435',15,'#126d71',True)
    text(40,61,'同一条手物轨迹，相机能看到什么？',34,'#172b42',True)
    text(40,115,'gt16@53000 在仿真中执行 944 拍。下图按深度相机视角展示同一控制拍，右列回放实测延迟。',17)
    titles=[('MuJoCo 参考','原生深度 · 可见表面'),('L1b  几何投影','1 万表面点 · 深度缓冲'),('可见区域差异','同一像素射线对照'),('L4  Student 输入','混合 XYZRGB · 1,024 点')]
    clk=make_clock(len(g),1000,'normal')
    for j,(a,b) in enumerate(titles):
        text(183+318*j,166,a,20,bold=True,anchor='mt')
        text(183+318*j,196,b,14,'#547086',anchor='mt')
    for row,k in enumerate(ks):
        top=227+row*244
        with np.load(refroot/f'{k:03d}.npz') as r:
            ref,box,rz,*_=reference(cam,r)
        a=cam(g[k:k+1],o[k:k+1],'L1b',diag=True)
        mask=(a['mask']&a['roi'])[0].numpy()
        cb=(cam.idx[a['ids'][0]]==54).numpy()&mask
        sample=sample_window(g,o,clk,k,1)
        obs=cam.timed(sample,1000)
        pts=obs['cloud'][0]
        uv=cam.uv.numpy()
        for j in range(4):
            x=183+318*j
            rect(x-150,top,300,209,'#142638' if j<3 else '#ced8e1',12)
            if j<2:
                m=[ref,mask][j]
                b=[box,cb][j]
                color=np.where(b[:,None],np.array([255,185,80]),np.array([150,203,221]))
                dots(x,top+105,uv[m],color[m],1.43)
            elif j==2:
                u=ref|mask
                c=np.broadcast_to([68,100,119],(len(u),3)).copy()
                c[ref&~mask]=[255,126,106]
                c[mask&~ref]=[70,229,182]
                dots(x,top+105,uv[u],c[u],1.54)
            else:
                coords=cam._project((pts[:,:3]-cam.o)@cam.r,cam.depth).numpy()
                dots(x,top+105,coords,pts[:,3:].numpy()*255,1.93)
        labels=[f'控制拍 {k}    /    参考帧 {int(z["cursor"][k])}',f'采到方块点 {int(a["box"].sum())} 个',f'手物 IoU  {iou(mask,ref):.3f}     方块 IoU  {iou(cb,box):.3f}',f'帧龄   深度 {int(round(float(sample["depth_age_ms"][0])))} ms    RGB {int(round(float(sample["rgb_age_ms"][0])))} ms']
        for j,s in enumerate(labels):text(183+318*j,top+217,s,14,'#375069',False,'mt')
    for x,c,s in [(38,'#8ac4de','手和腕部'),(189,'#ffb950','方块'),(316,'#446477','共同可见'),(477,'#ff7e6a','投影漏点'),(637,'#46c9a4','投影多出的点')]:
        rect(x,974,15,15,c,4);text(x+23,973,s,14)
    text(38,1006,'前两列按来源着色，仅用于检查可见性。策略接收右列的颜色，不接收分割标签。数据来自仿真回放，未执行 Stage 2 闭环控制。',14,'#556c80')
    canvas.resize((1320,1036),Image.Resampling.LANCZOS).save(ROOT/'checks/D435_validation.png')
if __name__=='__main__':main()
