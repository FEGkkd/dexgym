# chris 2026-12-25 15:37: the lift comes from the other hand not pressing.  Left thumb on the robot pushes only 0.2-0.6 deg at 7.7-7.9 s (simulation 1.2-2.0) in all six runs.  Same policy, 16 fitted hands, left hand weaker at 7.4-8.4 s, alone and with the late right index finger
import json,copy; J=[j for j in json.load(open("why/my_mjw_kc_06000_fc_46000_s_39000_x_41000_h1_41000.json")) if j["name"].startswith("fc_46000__")][:48:3]; out=[]
Lth={"0":-2,"2":-2,"3":-2}; Lth4={"0":-4,"2":-4,"3":-4}; Lall={**Lth,"8":-2,"10":-2,"12":-2,"14":-2}; R1={"24":-3,"25":3,"26":-4}; R2={"24":-6,"25":5,"26":-6}
def add(tag,h=None,kp=None):
    for j in J:
        q=copy.deepcopy(j); q["name"]=tag+"__"+j["name"].split("__")[1]; q["until"]=460; q["hlag"]=[.035,.035]
        if h: q["hold"]=[370,415,h]
        if kp: q["hkp"]=[x*kp for x in q["hkp"][:20]]+q["hkp"][20:]
        out.append(q)
add("Lth",Lth); add("Lth4",Lth4); add("Lall",Lall); add("LthR1",{**Lth,**R1}); add("Lth4R2",{**Lth4,**R2}); add("LallR1",{**Lall,**R1}); add("Lkp",None,.4); add("LkpR1",R1,.4)
json.dump(out,open("why/left46.json","w")); print(len(out))
