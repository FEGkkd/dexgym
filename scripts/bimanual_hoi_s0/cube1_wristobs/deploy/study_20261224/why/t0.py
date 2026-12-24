from lib import *
i=B0.info; print(i["action"],i["start_hold"]); o=rec("130614"); print({k:v.shape for k,v in o.items() if hasattr(v,"shape")}, o["info"][:3], o["info"][-1])
f=net("s_39000"); a=f(o["obs"][100:140]); print(np.abs(a-o["action"][100:140]).max())
print("cmd",o["cmd"][150][:14].round(3)); print(o["wrist"].shape,o["seen"].shape)
