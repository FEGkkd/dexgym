# more robots (seeds 40-47) for the right wrist alone, first 4.7 s, 0.7 x friction
import json,subprocess,time
D='artifacts/cube_new1/deploy/'; S=D+'new1_s_39000_low.npz'; X=D+'new1_x_41000_low.npz'; V=D+'new1_v_41000_low.npz'
RW=[43,44,45,49,50,51]; p=lambda n,a: n+'='+json.dumps(dict(bundle=a)); v=lambda n,a,b,idx: n+'='+json.dumps(dict(bundle=a,gate=dict(b=b,idx=idx)))
for i,vs in enumerate([[p('x_plain',X),v('x_rw39',X,S,RW)],[v('s_rwX',S,X,RW),p('s_plain',S)]]): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whygate.sh',f'wg_1{i}_x0.7_40',S,'235','0.7','40','8']+vs); time.sleep(3)
