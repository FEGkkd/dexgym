# new1_va as ONE network for the whole clip against its start v42000 (also alone), at 43000, 44000, 45000 and the end 45600. Plan fixed 2026-12-24 20:20:
#  hard set of 2 seeds x 128 robots x (4 weak-hand conditions, ordinary, low friction) beside the training on card 0, then the exams at 0.7 and 1 x friction, seeds 32 and 40 (v42000 alone: 60/64 and 58/64).
#  Better than v42000 = more successes in the hard set (paired p < 0.05) and not more than 6 of 128 fewer in the exams.
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; P=/DATA/dexgym/venv/bin/python; S=scripts/bimanual_hoi_s0/cube1_wristobs; D=artifacts/cube_new1/deploy; R=artifacts/cube_new1/runs
for k in 43000 44000 45000 45600; do A=$R/new1_va/checkpoint_$k.actor.pt; B=$D/new1_va_${k}_low.npz
  while [ ! -s $A ]; do sleep 10; done; sleep 5; [ -s $B ] || CARD=0 bash $S/sim2sim/run.sh ../deploy/swap_net.py $D/n15_s3_a.npz $A $B > ../logs/va_export_$k.log 2>&1
  for s in 51 52; do $P - $k $s <<'P'
import json, sys
k, s = sys.argv[1:]; w = [.3, .6]
cond = {'weak offset x2': dict(stiff=w, add=2), 'weak x +5': dict(stiff=w, more=[[-2.5, 0., 0.], [2.5, 0., 0.]]), 'weak z -5': dict(stiff=w, more=[[0., 0., 2.5], [0., 0., -2.5]]), 'very weak': dict(stiff=[.25, .4]), 'ordinary': {}, 'low friction': dict(mu=[.17, .3])}
json.dump({'m': 128, 'seed': int(s), 'mu': [.25, .45], 'groups': [{'name': f'{c} | {n}', 'nets': [[0, x]], **o} for c, o in cond.items() for n, x in (('v42', 'v_42000'), ('va', f'va_{k}'))]}, open(f'/DATA/dexgym/wristobs/tmp/m2/c/va_{k}_{s}.json', 'w'))
P
  ARENA=6 CARD=0 bash ../tmp/m2/c/croll2.sh va_${k}_$s; done; echo done > ../logs/va_$k.hard
  for z in 32 40; do for g in 0.7 1; do MAXJ=8 bash ../tmp/why/whysim.sh va_${k}_x${g}_$z $D/new1_h1_41000_low.npz 714 $g $z 8 "va={\"bundle\":\"$B\"}"; done; done; echo done > ../logs/va_$k.all; done
