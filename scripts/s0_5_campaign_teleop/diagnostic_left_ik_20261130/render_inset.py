from pathlib import Path
import json,sys,subprocess
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha,write_json
from reprocess_sdk_hand_zero import load_json
from scan_hold import robot_model
from hold_common import roots
from probe import Probe
from screen_causal_rmb_physics import Reason

D,O,Z,X=map(Path,sys.argv[1:])
probe_fk=Probe(X)
frames_by_root={r['root']:np.asarray(load_json(Path(r['manifests']['native']['path']))['calibration']['native_frames'])[1] for r in roots(Z)}
robot=robot_model(D)
m=robot.model
state=mujoco.MjData(m)
W,H=600,374
WIDTH,HEIGHT=1226,584
m.vis.global_.offwidth=max(m.vis.global_.offwidth,W)
m.vis.global_.offheight=max(m.vis.global_.offheight,H)
cam=mujoco.MjvCamera()
cam.type=mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:]=[.18,-.13,.99]
cam.azimuth=122
cam.elevation=-19
cam.distance=1.88
font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
bold="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fn=lambda n,b=False:ImageFont.truetype(bold if b else font,n,index=2)
NAVY,SLATE,RED,GREEN,AMBER="#18344a","#486274","#a33d32","#17694c","#8b5e1a"
titles={"A":"IK 失败码 · 同一位姿有合法解","B":"关节余量拒绝 · 换解恢复跟踪",
        "C":"原腕姿态 · 多数解卡在 5° 余量","D":"臂展内 · 多数未找到完整位姿解",
        "E":"HOLD 最多的母源 · 同一位姿换解"}
modes={"ORIGINAL_LEFT_HOLD":"原生保持","ALTERNATE_EXACT":"合法替代解","ALTERNATE_RATE_LIMITED":"限速接近替代解",
       "NO_LEGAL_EXACT_BRANCH":"未找到合法解 · 左臂保持","ALTERNATE_WHOLE_BODY_BLOCKED":"整身约束未通过 · 左臂保持",
       "SHARED_HAND_PROJECTION_FAILED":"共同手部微调失败","NOT_EXECUTED":"保护后未执行"}
bad={"COMMAND_RATE":"指令步幅保护","ACTUAL_LIMIT":"子步关节约束","ACTUAL_CONTACT":"子步接触保护",
     "ACTUAL_SPEED":"子步速度保护","ACTUAL_CLEARANCE":"子步净空保护","NOMINAL_CLEARANCE":"静态净空检查",
     "NOMINAL_CONTACT":"静态接触检查"}
clips=load_json(O/"clip-plan.json")["clips"]
results={k["name"]:load_json(O/(k["name"]+".json")) for k in clips}
poster_name=max(results,key=lambda k:results[k]["tracking_recovered_vs_hold"])
def geom(renderer,q,target):
    state.qpos[robot.q_indices]=q
    mujoco.mj_forward(m,state)
    renderer.update_scene(state,camera=cam)
    scene=renderer.scene
    pos=target[:3,3]
    g=scene.geoms[scene.ngeom]
    blue=np.array([.12,.57,1.,1.],np.float32)
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.full(3,.018),pos,np.eye(3).ravel(),blue)
    scene.ngeom+=1
    g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),blue)
    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.008,pos,pos+.075*target[:3,0])
    scene.ngeom+=1
    return Image.fromarray(renderer.render()).copy()

outfile=O/"left-arm-hold-compare.mp4"
png=O/"left-arm-hold-compare.png"
cmd=["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}","-r","25","-i","-",
     "-an","-c:v","libx264","-crf","21","-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(outfile)]
def lane(rr,page,draw,i,bank,label,x,q_prev,origin,base_frame):
    count=int(bank[label+"_substeps"][i])
    mask=bank[label+"_substep_mask"][i]
    if count:
        q_prev=bank[label+"_substep_q"][i,np.flatnonzero(mask)[-1]].copy()
    page.paste(geom(rr,q_prev,bank["world_goal"][i,0]),(x,112))
    rc=int(bank[label+"_reason"][i])
    tag=str(bank[label+"_mode"][i])
    state=modes[tag]
    if rc>=0 and rc!=Reason.COMPLETE:
        state=bad.get(Reason(rc).name,Reason(rc).name)
    text=f"MuJoCo 实测 {count}/10 子步" if count else "当前拍未执行 · 显示最近实测姿态"
    fg=GREEN if bool(bank[label+"_track"][i]) else SLATE if count==10 else RED
    draw.text((x,499),text+"  /  "+state,font=fn(16,True),fill=fg)
    if count:
        offset=((base_frame@probe_fk.fk(0,q_prev[:7]))[:3,3]-bank["world_goal"][i,0,:3,3])*1000
        x0,y0=x+W-148,355
        draw.rounded_rectangle((x0,y0,x0+138,y0+124),radius=7,fill="#edf4f7",outline="#c0d2dc")
        draw.text((x0+7,y0+4),"左腕位置偏差",font=fn(14,True),fill=NAVY)
        cx,cy=x0+69,y0+68
        draw.line((cx-55,cy,cx+55,cy),fill="#b8cbd4",width=1)
        draw.line((cx,cy-33,cx,cy+33),fill="#b8cbd4",width=1)
        px=cx+float(np.clip(offset[0]*1.50,-51,51))
        py=cy-float(np.clip(offset[2]*1.50,-33,33))
        draw.line((cx,cy,px,py),fill="#a13e6b",width=2)
        draw.ellipse((cx-5,cy-5,cx+5,cy+5),outline="#0878e9",width=2)
        draw.ellipse((px-3,py-3,px+3,py+3),fill="#a13e6b")
        draw.text((x0+7,y0+105),f"前后偏差 {offset[1]:+.1f} mm",font=fn(12),fill=NAVY)
    error=bank[label+"_error"][i]
    ecc=f"左腕误差 {error[0]:.1f} mm / {error[1]:.1f}°" if count and np.isfinite(error).all() else "当前拍无反馈"
    draw.text((x,534),ecc+"   "+origin,font=fn(16),fill=NAVY)
    return q_prev
frames=0
with mujoco.Renderer(m,height=H,width=W) as rr,subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for item in clips:
        name=item["name"]
        report=results[name]
        b=np.load(O/(name+".npz"),allow_pickle=False)
        goal=b["world_goal"]
        n=len(goal)
        base,alt=b["held_initial_q"],b["alt_initial_q"]
        gain=np.flatnonzero(b["recovered"])
        poster_at=int(gain[len(gain)//2]) if len(gain) else n//2
        for i in range(n):
            page=Image.new("RGB",(WIDTH,HEIGHT),"#eaf1f5")
            pen=ImageDraw.Draw(page)
            pen.text((10,6),f"{name}  {titles[name]}    {b['tick_ns'][i]*1e-9:.2f} 秒",font=fn(27,True),fill=NAVY)
            pen.text((10,49),f"{item['split']} {item['root'][8:16]}   原 START 与腕目标   关节预留 5°   蓝圈为目标，紫点为实测   0.5×",font=fn(17),fill=SLATE)
            pen.text((10,81),"原生左臂 HOLD",font=fn(20,True),fill=NAVY)
            pen.text((616,81),"尝试合法的 Marvin IK 替代解",font=fn(20,True),fill=NAVY)
            i0=report["held"]["tracking_10mm_5deg"]
            i1=report["alternate"]["tracking_10mm_5deg"]
            base=lane(rr,page,pen,i,b,"held",10,base,f"本段跟上 {i0}/{n}",frames_by_root[item["root"]])
            alt=lane(rr,page,pen,i,b,"alt",616,alt,f"本段跟上 {i1}/{n}",frames_by_root[item["root"]])
            if name==poster_name and i==poster_at:
                page.save(png)
            enc.stdin.write(page.tobytes())
            frames+=1
    enc.stdin.close()
    if enc.wait()!=0: raise RuntimeError("Video encoder failed")
metadata=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=nb_frames,duration,r_frame_rate","-of","json",str(outfile)]))
assert int(metadata["streams"][0]["nb_frames"])==frames
write_json(O/"visual-receipt.json",{"scope":"DIAGNOSTIC_ONLY","frames":frames,"playback_speed":.5,
    "duration_s":frames/25,"poster_clip":poster_name,"media":{p.name:file_sha(p) for p in (outfile,png)}})
print(metadata,flush=True)
