# does any simulated group reproduce the robot's course? robot means of the lag runs against the lag robots of each GPU group (rms over the points, deg and mm together)
import numpy as np, os
print(sorted(f for f in os.listdir('/DATA/dexgym/wristobs/tmp/m2/b') if f.endswith(('.npz','.json','.py','.sh'))))
