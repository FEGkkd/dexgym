"""Run offline checks from this directory within the pinned CPU environment."""
import sys,os,runpy
from pathlib import Path
path=Path(__file__).resolve().parent
sys.path[:0]=[str(path),str(path.parent/'s0_fixed_1219')]
os.chdir(path)
sys.argv.pop(0)
runpy.run_path(sys.argv[0],run_name='__main__')
