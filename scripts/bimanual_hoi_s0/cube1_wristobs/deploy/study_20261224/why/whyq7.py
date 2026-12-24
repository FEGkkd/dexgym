# without the installed correction and finger limit, 16 robots each, paired with the exams (seeds 32-35)
import json,subprocess,time
src=open('/DATA/dexgym/wristobs/tmp/why/whyq.py').read(); exec(src[:src.index('Q=[')])
for g in (.7,1): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whysim.sh',f'wy_nc_x{g}_32',B['s39'],'0',str(g),'32','4',v('s39',tag='nocorr',correct=None),v('h1',tag='nocorr',correct=None)]); time.sleep(3)
