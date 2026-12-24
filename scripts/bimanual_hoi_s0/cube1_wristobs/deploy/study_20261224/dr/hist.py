# all exams ever run on new1 policies: success (held to the end, within 30 deg), end, median end time; one line per folder and group suffix
import numpy as np,glob,os,csv,sys,re
R="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim"; rows=[]
for d in sorted(os.listdir(R)):
    if d.startswith("dr_"): continue
    G={}
    for f in glob.glob(f"{R}/{d}/*/hands.npz"):
        n=f.split("/")[-2]; m=re.match(r"r\d_([a-zA-Z]+)_?\d*$",n); g=m.group(1) if m else "-"
        try: e=np.load(f)["err"]
        except Exception: continue
        ok=len(e)>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60; G.setdefault(g,[]).append((ok,len(e)>=714,len(e)/50))
    for g,v in G.items():
        if len(v)>=8: v=np.array(v,float); rows.append([d,g,len(v),int(v[:,0].sum()),int(v[:,1].sum()),round(float(np.median(v[:,2])),1)])
w=csv.writer(open("/DATA/dexgym/wristobs/tmp/dr/all_exams.csv","w")); w.writerow(["folder","group","runs","success","to_the_end","median_s"]); w.writerows(rows); print(len(rows))
