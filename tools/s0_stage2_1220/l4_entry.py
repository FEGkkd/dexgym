"""Keep the same module search path in the parent and spawned physics workers."""
import os
from pathlib import Path
import runpy
import sys

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'s0_fixed_1219')]
if __name__=='__main__':
    # The local Isaac Python distribution provides torch; its shared venv is appended last.
    if os.environ.get('L4_EXTRA_SITE'):
        import torch
        sys.path.append(os.environ['L4_EXTRA_SITE'])
    sys.argv.pop(0)
    sys.argv[0]=str(here/sys.argv[0])
    runpy.run_path(sys.argv[0],run_name='__main__')
