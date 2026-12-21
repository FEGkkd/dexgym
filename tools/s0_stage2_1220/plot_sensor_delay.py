"""Matched timing interventions on the same nominal. Reads the audited ZIP only."""
from pathlib import Path
import sys,json,zipfile
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
root=Path(__file__).parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else root/'sensor_traces.zip'
archive=zipfile.ZipFile(source)
def read(name):return json.loads(archive.read(name+'.json'))
@lru_cache(None)
def ft(n,b=False):
    if sys.platform=='win32':
        return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n*2)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n*2,index=2)
W=1440;H=815
paper='#f2f6f9';ink='#192c45';muted='#526881';old='#bd4c30';new='#007b78';grid='#dce4ed'
im=Image.new('RGB',(2*W,2*H),paper)
d=ImageDraw.Draw(im)
def xy(x,y):return int(x*2),int(y*2)
def label(x,y,v,n=17,c=ink,b=False,a='lm'):
    d.text(xy(x,y),str(v),font=ft(n,b),fill=c,anchor=a)
def line(x,y,u,v,c=grid,w=1):
    d.line([xy(x,y),xy(u,v)],fill=c,width=int(w*2))
def curve(values,X,Y,color):
    pts=[xy(X(i),Y(v)) for i,v in enumerate(values)]
    d.line(pts,fill=color,width=5,joint='curve')
    x,y=pts[-1];d.ellipse((x-6,y-6,x+6,y+6),fill=color)
label(36,39,'S0    /    STAGE 2     •     D435     /     时序对照',17,new,True)
label(36,90,'保持相机更新节奏，只改变新画面的时间',32,ink,True)
label(1403,39,'冻结 S1-D@R8    ·    摩擦 0.22    ·    种子 1000',18,ink,True,'rm')
for x,txt,color in [(855,'按实测曝光时间取图',old),(1123,'到达时同步取深度和颜色',new)]:
    line(x,90,x+32,90,color,3);label(x+44,90,txt,17,color,True)
for i,(name,cn) in enumerate([('normal','正常负载'),('load','重负载')]):
    a=read('L4_'+name+'/nominal_0');b=read('diagnostics/instant_'+name)
    common=min(a['steps'],b['steps'])
    assert a['frames'][:common]==b['frames'][:common]
    assert a['repeat'][:common]==b['repeat'][:common]
    x=32+696*i
    d.rounded_rectangle((*xy(x,140),*xy(x+680,689)),radius=26,fill='white')
    label(x+23,175,cn+'   '+name,22,ink,True)
    label(x+655,175,'前 '+str(common)+' 拍的更新时刻完全相同',16,muted,False,'rm')
    for j,(r,color) in enumerate([(a,old),(b,new)]):
        label(x+23+j*325,218,('原时序' if not j else '同步取图')+'   达标 '+str(r['ok'])+' / 944 拍',19,color,True)
    left=x+74;right=x+651
    X=lambda k:left+(right-left)*k/359
    for top,key,title,limit,upper in [(287,'pos','位置误差  /  mm',10,40),(495,'rot','旋转误差  /  °',15,120)]:
        bot=top+132
        y=lambda v:bot-(bot-top)*v/upper
        label(x+23,top-25,title,17,ink,True)
        if key=='rot':label(right,top-26,'前 360 个控制拍',15,muted,False,'rm')
        for val in (0,upper//2,upper):
            yy=y(val);line(left,yy,right,yy)
            label(left-12,yy,val,14,muted,False,'rm')
        for step in (1,60,120,180,240,300,360):
            xx=X(step-1);line(xx,top,xx,bot)
            label(xx,bot+19,step,14,muted,False,'mm')
        for k in range(left,right,10):line(k,y(limit),k+5,y(limit),'#b53e5d',1)
        label(left-12,y(limit),limit,14,'#b53e5d',True,'rm')
        for r,color in [(a,old),(b,new)]:
            v=r['trace'][key][:360]
            if max(v)>upper:raise ValueError((name,key,max(v)))
            curve(v,X,y,color)
        if a['steps']<360:
            xx=X(a['steps']-1)
            for yp in range(top,bot,8):line(xx,yp,xx,min(bot,yp+4),old,1)
            label(xx-12,top+12,'原时序止于第 '+str(a['steps'])+' 拍',14,old,True,'rm')
label(36,733,'横轴为控制拍。虚线标出 10 mm 和 15° 达标线。曲线只展示前 360 拍，达标拍数按完整 944 拍计算。',18,ink)
label(36,774,'同步取图仍然会复用旧帧。它同时去掉了新包传输前的滞后和深度与颜色的曝光时间差。两组均为仿真诊断。',17,muted)
im.resize((W,H),Image.Resampling.LANCZOS).save(source.parent/'sensor_delay.png')
