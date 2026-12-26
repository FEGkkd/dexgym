# tests: does a right hand that closes a little late (as measured at 7.4-7.7 s on the robot) make the index finger catch the lower edge and lift the right end?  24 fitted hands per variant, policy fc_46000
import json,copy; J=[j for j in json.load(open("why/my_mjw_kc_06000_fc_46000_s_39000_x_41000_h1_41000.json")) if j["name"].startswith("fc_46000__")][:48:2]; out=[]
print(len(J),J[0].get("hlag"),{k:type(J[0][k]).__name__ for k in ("hfric","hlag","hkp","hkv")})
def add(tag,f):
    for j in J: q=copy.deepcopy(j); q["name"]=tag+"__"+j["name"].split("__")[1]; f(q); out.append(q)
lag=lambda x:(lambda q:q.__setitem__("hlag",[q["hlag"][0],q["hlag"][1]+x]))
def fric(m):
    def f(q): v=q["hfric"]; s=isinstance(v,str); v=json.loads(v) if s else list(v); v=v[:20]+[x*m for x in v[20:]]; q["hfric"]=json.dumps(v) if s else v
    return f
hold=lambda a,b,d:(lambda q:q.__setitem__("hold",[a,b,d]))
add("lag40",lag(.04)); add("lag80",lag(.08)); add("fric2",fric(2)); add("fric3",fric(3)); add("idx",hold(370,386,{"24":-3,"25":3,"26":-4})); add("idx2",hold(370,392,{"24":-6,"25":5,"26":-6}))
json.dump(out,open("why/idx46.json","w")); print(len(out))
