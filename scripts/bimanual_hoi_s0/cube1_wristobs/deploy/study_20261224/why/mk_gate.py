# check_sim_why.py = check_sim_hold.py + option "gate": {"b": BUNDLE_B, "idx": [action indices], "from": c0, "to": c1}: these outputs (0-39 fingers, 40-42/43-45 left/right wrist shift, 46-48/49-51 left/right wrist turn) come from network B in controls c0..c1, all others from the bundle
p='/DATA/dexgym/wristobs/tmp/sink/check_sim_hold.py'; s=open(p).read(); a="far=j['far']); assert abs(core.g.W-W)"; assert s.count(a)==1
add="""far=j['far'])
    if j.get('gate'):
        g_=j['gate']; pb_=C.Policy(C.Bundle(g_['b'])); act0_=core.policy.act; ix_=np.array(g_['idx'],int); lo_,hi_=g_.get('from',0),g_.get('to',10**6)
        def act_(obs):
            y=np.array(act0_(obs)); k_=core.policy.step_n or 0
            if lo_<=k_<hi_: pb_.step_n=k_; y[ix_]=pb_.act(obs)[ix_]
            return y
        core.policy.act=act_
    assert abs(core.g.W-W)"""
open('/DATA/dexgym/wristobs/tmp/why/check_sim_why.py','w').write(s.replace(a,add))
w=open('/DATA/dexgym/wristobs/tmp/why/whysim.sh').read(); open('/DATA/dexgym/wristobs/tmp/why/whygate.sh','w').write(w.replace('../tmp/sink/check_sim_hold.py','../tmp/why/check_sim_why.py'))
