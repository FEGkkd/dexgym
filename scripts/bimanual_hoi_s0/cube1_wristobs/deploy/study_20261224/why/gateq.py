# which part of the commands makes the first turn: outputs of new1_x@41000 replaced by the ones of new1_s@39000 and the other way round, first 4.6 s, 0.7 x friction
import json,subprocess,sys,time
D='artifacts/cube_new1/deploy/'; S=D+'new1_s_39000_low.npz'; X=D+'new1_x_41000_low.npz'
RW=[43,44,45,49,50,51]; LW=[40,41,42,46,47,48]; RT=[20,21,22,23]; RF=list(range(24,40)); LF=list(range(20))
v=lambda n,a,b,idx: n+'='+json.dumps(dict(bundle=a,gate=dict(b=b,idx=idx)))
Q=[[v('x_rw39',X,S,RW),v('x_rt39',X,S,RT)],[v('x_fing39',X,S,LF+RT+RF),v('x_lw39',X,S,LW)],[v('s_rwX',S,X,RW),v('s_fingX',S,X,LF+RT+RF)],[v('x_wr39',X,S,RW+LW),v('s_wrX',S,X,RW+LW)],[v('x_lf39',X,S,LF),v('x_rf39',X,S,RF)]]
for i,vs in enumerate(Q): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whygate.sh',f'wg_{i:02d}_x0.7_32',S,'292','0.7','32','8']+vs); time.sleep(3)
