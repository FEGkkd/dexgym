# two figures for the report, drawn with PIL (no matplotlib here)
from lib import *; from PIL import Image,ImageDraw,ImageFont
from q4 import blk,err; from q1b import D as D1
FT=W+'fonts/NotoSansCJK-Regular.ttc'; Z=2; fo=lambda s: ImageFont.truetype(FT,int(s*Z),index=2)
BG='#ffffff'; INK='#1f2328'; SUB='#5b6370'; GRID='#e6e8eb'; BLUE='#257de0'; OR='#f47230'
class Fig:
    def __init__(s,w,h): s.im=Image.new('RGB',(w*Z,h*Z),BG); s.d=ImageDraw.Draw(s.im)
    def t(s,x,y,a,size=13,c=INK,an='lm'): s.d.text((x*Z,y*Z),a,font=fo(size),fill=c,anchor=an)
    def line(s,P,c,w=2,dash=False):
        P=[(x*Z,y*Z) for x,y in P]
        if dash:
            for a,b in zip(P[::2],P[1::2]): s.d.line([a,b],fill=c,width=int(w*Z))
        else: s.d.line(P,fill=c,width=int(w*Z),joint='curve')
    def panel(s,x,y,w,h,title,sub,xr,yr,xt,yt,series,marks=(),bands=()):
        s.t(x,y-44,title,15); s.t(x,y-22,sub,12,SUB); X=lambda v: x+(v-xr[0])/(xr[1]-xr[0])*w; Y=lambda v: y+h-(v-yr[0])/(yr[1]-yr[0])*h
        for a,b,c,l in bands: s.d.rectangle([X(a)*Z,y*Z,X(b)*Z,(y+h)*Z],fill=c); s.t((X(a)+X(b))/2,y+10,l,11,SUB,'mm')
        for v in yt: s.line([(x,Y(v)),(x+w,Y(v))],GRID if v else '#b9bec6',1); s.t(x-8,Y(v),f'{v:g}',11,SUB,'rm')
        for v in xt: s.t(X(v),y+h+14,f'{v:g}',11,SUB,'mm')
        s.t(x+w,y+h+32,'时间（秒）',11,SUB,'rm')
        for c,T,V in series:
            P=[(X(a),min(max(Y(b),y),y+h)) for a,b in zip(T,V) if xr[0]<=a<=xr[1] and np.isfinite(b)]
            if len(P)>1: s.line(P,c)
        for px,py,l,c in marks: s.d.ellipse([(X(px)-4)*Z,(Y(py)-4-0)*Z,(X(px)+4)*Z,(Y(py)+4)*Z],fill=c) if c else None; s.t(X(px)+(8 if c else 0),Y(py),l,12)
    def legend(s,x,y,items):
        for c,l in items: s.line([(x,y),(x+22,y)],c,3); s.t(x+28,y,l,12); x+=40+s.d.textlength(l,font=fo(12))/Z
    def bars(s,x,y,w,title,sub,rows,mx,lw,rh=30):
        s.t(x,y-44,title,15); s.t(x,y-22,sub,12,SUB); x0=x+lw
        for i,(l,v,n,c) in enumerate(rows):
            yy=y+8+i*rh; s.t(x0-8,yy+8,l,12,INK,'rm'); L=v/n/mx*(w-lw-70); s.d.rounded_rectangle([x0*Z,yy*Z,(x0+max(L,2))*Z,(yy+16)*Z],radius=4*Z if L>8 else 0,fill=c)
            if L>8: s.d.rectangle([x0*Z,yy*Z,(x0+4)*Z,(yy+16)*Z],fill=c)
            s.t(x0+max(L,2)+8,yy+8,f'{v}/{n}',12)
        s.line([(x0,y),(x0,y+8+len(rows)*rh)],'#b9bec6',1)
OUT=W+'tmp/why/'; B_,X_=NOON+SUC,X41
if 1:
    f=Fig(1180,470); f.t(40,26,'第一次转动：41000 轮的右手腕高约 4 毫米、横移也晚，方块没跟着转',18); f.legend(40,54,[(BLUE,'39000 轮（实机 7 次，都转过去）'),(OR,'41000 轮（实机 2 次，都卡住）')])
    sm=lambda v: np.convolve(np.r_[[v[0]]*2,v,[v[-1]]*2],np.ones(5)/5,'valid')
    ser=lambda k,sg=1: [(c,np.arange(len(D1[r][k]))/50,sg*sm(D1[r][k])) for c,rs in ((BLUE,B_),(OR,X_)) for r in rs]
    f.panel(70,140,290,250,'右手腕比参考高多少（实机）','毫米',(1,3.5),(-5,20),(1,1.5,2,2.5,3,3.5),(-5,0,5,10,15,20),ser('R wrist z'))
    f.panel(440,140,290,250,'方块绕长轴落后多少（实机）','度，越大越落后',(1,4.4),(-10,70),(1,2,3,4),(0,20,40,60),ser('block behind long axis',-1))
    rows=json.load(open(OUT+'fig1.json')); f.bars(780,140,380,'仿真：只换一部分指令，谁会转不过去','低摩擦（0.17–0.39），第一次转动失败的比例',[(l,v,n,OR if c else BLUE) for l,v,n,c in rows],max(v/n for _,v,n,_ in rows),186); f.im.save(OUT+'why_first_turn.png')
if 1:
    f=Fig(1180,470); f.t(40,26,'第 8 秒以后：中午两次在 9.5 秒后没有追回来，下午五次追回来了；仿真里重现不了这个差别',18); f.legend(40,54,[(OR,'后半段 39000 轮（中午 2 次，都没转完）'),(BLUE,'后半段 41000 轮（下午 5 次，都成功）')])
    a=[];b=[]
    for c,rs in ((BLUE,SUC),(OR,NOON)):
        for r in rs:
            o=rec(r); n=len(o['cmd']); t=np.arange(n)/50; l=np.degrees(o['cmd'][:,14+21]-o['joints'][:,14+21]); a.append((c,t,sm(l))); q,_=blk(o); mm,rv=err(q); b.append((c,t,sm(np.linalg.norm(rv,axis=1))))
    f.panel(70,140,290,250,'右手拇指顶着方块的程度（实机）','度，指令减实际角度',(7,8.4),(-5,12),(7,7.4,7.8,8.2),(-5,0,5,10),a)
    f.panel(440,140,290,250,'方块转角离参考多远（实机）','度',(7,13),(0,80),(7,8,9,10,11,12,13),(0,20,40,60,80),b)
    rows=json.load(open(OUT+'fig2.json')); f.bars(780,140,380,'仿真：从实机记录的状态接着跑','低摩擦，成功次数；5.8 秒用下午的状态，其余用中午的',[(l,v,n,OR if c else BLUE) for l,v,n,c in rows],1,186); f.im.save(OUT+'why_after_8s.png')
