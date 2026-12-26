import numpy as np; from scipy.spatial.transform import Rotation as R
z=np.load("/DATA/dexgym/wristobs/code/artifacts/cube_new1/banks/arm_speed_new1_low.npz"); P=z["speed_per_twist"]/float(z["cap_rad_s"])
def tw(x): q=x[:,:,3:]; r=(R.from_quat(q[1:].reshape(-1,4))*R.from_quat(q[:-1].reshape(-1,4)).inv()).as_rotvec().reshape(-1,2,3); t=np.concatenate([(x[1:,:,:3]-x[:-1,:,:3]),r],-1)/.02; return np.vstack([t[:1]*0,t])
