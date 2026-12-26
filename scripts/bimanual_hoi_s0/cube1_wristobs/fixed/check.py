# check.py RUN_MANIFEST [FIXED]: what does a run train with that the fixed settings of the block task (block_20261226.json) do not have?  Prints every difference; the object points are listed apart.
import json, pathlib, sys
SKIP = {'identity.run_id', 'identity.task_fingerprint', 'identity.learner.max_iterations', 'runtime.git_commit', 'runtime.git_status', 'planned_formal_evaluations', 'initial_hashes.actor', 'initial_hashes.critic',
        'runtime.switches.DEXGYM_REPLAY_SCRATCH', 'identity.learner.run_id'}
POINTS = {'runtime.switches.DEXGYM_OBJECT_POINTS', 'identity.actor_architecture.object_points', 'runtime.switches.DEXGYM_CAPTURE_ARENA_GB'}
def flat(d, p=''):
    if not isinstance(d, dict): return {p[:-1]: d}
    return {k: v for name, part in d.items() for k, v in flat(part, f'{p}{name}.').items()}
load = lambda path: flat(json.loads(pathlib.Path(path).read_text()))
run, fixed = load(sys.argv[1]), load(sys.argv[2] if len(sys.argv) > 2 else pathlib.Path(__file__).with_name('block_20261226.json')); bad = 0
if 'config.num_envs' not in run:
    print('a warm start: its manifest does not record environment, action, reward scales and termination; they come from the code')
    fixed = {k: v for k, v in fixed.items() if k in run or k.startswith(('identity.', 'runtime.'))}; run = {k: v for k, v in run.items() if not k.startswith('warm_start.')}
for key in sorted(run.keys() | fixed.keys()):
    if run.get(key) == fixed.get(key) or key in SKIP: continue
    points = any(key == p or key.startswith(p+'.') for p in POINTS); bad += not points
    print('points   ' if points else 'DIFFERENT', key, '| fixed:', str(fixed.get(key))[:90], '| run:', str(run.get(key))[:90])
print('same as the fixed settings' if not bad else f'{bad} differences'); sys.exit(bool(bad))
