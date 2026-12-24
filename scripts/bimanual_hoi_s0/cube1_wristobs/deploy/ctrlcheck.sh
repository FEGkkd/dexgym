# does the arm controller of the pose policy accept its start parameters? Private domain, localhost only, no drivers there, no supervised transport: it must stop at the next check ("missing supervised commissioning transport")
source /opt/ros/jazzy/setup.bash; source ~/teleop_ws/install/local_setup.bash; export ROS_DOMAIN_ID=94 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONDONTWRITEBYTECODE=1 DEX_POSE_POLICY=1; unset S0_COMMISSION_PROTOCOL S0_POLICY_FD
python3 -B - "$1" <<'P' > "${TMPDIR:-/tmp}/ctrlcmd.txt"
import importlib.util,importlib.machinery,os,sys
p=os.path.expanduser(sys.argv[1]); sys.path.insert(0,os.path.expanduser('~/teleop_ws/tools/sim2real'))
s=importlib.util.spec_from_loader('pc',importlib.machinery.SourceFileLoader('pc',p)); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('\n'.join(m.command()))
P
mapfile -t C < "${TMPDIR:-/tmp}/ctrlcmd.txt"; printf '%s\n' "${C[@]}" | grep -E "ratio|command_rate" | tr '\n' ' '; echo; timeout 10 "${C[@]}" 2>&1 | tail -2 | cut -c1-200
