# start-up check of the rebuilt controller in private domains, no robot, no real-time priority: t2.sh DOMAIN RATIO SMOOTHING
source /opt/ros/jazzy/setup.bash; source ~/teleop_ws/install/local_setup.bash
export LIM=$4 ROS_DOMAIN_ID=$1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1 DEX_POSE_POLICY=1 R=$2 L=$3; unset S0_POLICY_FD S0_POLICY_SESSION S0_COMMISSION_PROTOCOL
cd ~/teleop_ws/tools/sim2real; nice -n 19 taskset -c 16-31 /usr/bin/python3 - <<'P'
import os,sys,math,subprocess
sys.path.insert(0,'.'); import pair_controller as m
c=m.command(); r,l=int(os.environ['R']),float(os.environ['L']); assert 'sim2real_pose' in c[0]; c[0]='/tmp/claude-1000/s/019176107356/scratchpad/ctrl/build/whole_body_teleop_node'
c=[x for x in c if 'rt_priority' not in x]; c.pop(max(i for i,x in enumerate(c) if x=='-p' and (i+1==len(c) or c[i+1]=='-p'))) if any(x=='-p' and (i+1==len(c) or c[i+1]=='-p') for i,x in enumerate(c)) else None
c+=['-p','arm.control_thread_rt_priority:=0','-p','arm.analytic_sdk_velocity_ratio:=%d'%r,'-p','arm.max_command_rate_rad_sec:=%r'%math.radians(180.*r/100*.9),'-p','arm.command_velocity_lowpass_hz:=%r'%l,'-p','arm.max_tracking_error_rad:=%r'%math.radians(float(os.environ['LIM']))]
p=subprocess.run(['timeout','9']+c,capture_output=True,text=True); o=(p.stdout+p.stderr).splitlines()
print('limit',os.environ['LIM'],'ratio',r,'smoothing',l,'| exit',p.returncode,'|',[x[-130:] for x in o if 'FATAL' in x or 'rror' in x or 'what' in x][-2:] or 'accepted, last line: '+(o[-1][-130:] if o else '-'))
P
