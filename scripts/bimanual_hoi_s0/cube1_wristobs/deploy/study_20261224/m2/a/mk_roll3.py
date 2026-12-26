s=open("/DATA/dexgym/wristobs/tmp/dr/roll.py").read()
def r(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a[:90]); s=s.replace(a,b)
s=s[:s.index("new = not os.path.exists(out)")]
r("def policy(o, k):\n","""NB = len(LAB)
def policy(o, k):   # a block per label: s39, x41, h1 (x41 from the change at 5.8 s), "s39+PART@T" = s39000 with that part of the actions from x41000 from control T on, "h1-PART@T" = joined with that part from s39000
    a = one(nets[0], o); c = one(nets[1], o); w = float(mix[min(k, len(mix)-1)][1]); out_ = a.clone()
    for i_, l_ in enumerate(LAB):
        q_ = slice(i_*M, (i_+1)*M); h_ = (1-w)*a[q_]+w*c[q_]; name_, _, t_ = l_.partition('@'); t_ = int(t_ or 0)
        if name_ == 's39': y = a[q_]
        elif name_ == 'x41': y = c[q_]
        elif name_ == 'h1': y = h_
        else:
            base_, p_ = (name_[:3], name_[4:]) if name_[:3] == 's39' else (name_[:2], name_[3:]); y = (a[q_] if base_ == 's39' else h_).clone()
            if k >= t_:
                for x_ in p_.split('+'): y[:, PARTS[x_]] = (c if base_ == 's39' else a)[q_][:, PARTS[x_]]
        out_[q_] = y
    return out_
def policy_old(o, k):
""")
r("b = np.load(bundle);","LAB = os.environ.get('LAB','s39,h1,x41').split(','); assert n % len(LAB) == 0; M = n//len(LAB); b = np.load(bundle);")
s+=open("/DATA/dexgym/wristobs/tmp/m2/a/roll3_tail.py").read()
open("/DATA/dexgym/wristobs/tmp/m2/a/roll3.py","w").write(s)
