# Comparison of new1_pa (ranges as before) and new1_pb (narrowed) with their start new1_v@42000, 2026-12-24. Plan fixed at 19:15, before any result:
#  1. MuJoCo exam of the robot as the second half after new1_s@39000 (switch at 5.8 s, as new1_h2 = v42000): 0.7 and 1 x friction, seeds 32 and 40, the same robots as h2 (56/64 and 60/64).
#  2. Training physics with the hands as measured, after both trainings: 2 new seeds x 128 robots x 6 conditions; four hard ones (weak fingers with hand offset x 2, 5 mm sideways, 5 mm down, very weak) = 1024 per policy,
#     plus ordinary fingers at normal and at low friction. All policies meet the same robots.
#  A run counts as better only if both 43000 and 44000 beat v42000 in the hard set (paired, p < 0.05) and neither loses more than 6 of 128 in the exams.
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; P=/DATA/dexgym/venv/bin/python; S=scripts/bimanual_hoi_s0/cube1_wristobs; D=artifacts/cube_new1/deploy; R=artifacts/cube_new1/runs; O=../tmp/pair; mkdir -p $O
for k in 43000 44000; do for r in pa pb; do A=$R/new1_$r/checkpoint_$k.actor.pt; B=$D/new1_${r}_${k}_low.npz
  while [ ! -s $A ]; do sleep 10; done; sleep 5
  [ -s $B ] || CARD=1 bash $S/sim2sim/run.sh ../deploy/swap_net.py $D/n15_s3_a.npz $A $B > ../logs/pair_export_${r}_$k.log 2>&1
  $P $S/deploy/mix_bundle.py $O/${r}_$k.npz new1_$r$k $D/new1_s_39000_low.npz $B "[[0,1,0],[290,0,1]]"; done
  for z in 32 40; do for g in 0.7 1; do bash ../tmp/why/whysim.sh pair_${k}_x${g}_$z $D/new1_h1_41000_low.npz 714 $g $z 8 "pa={\"bundle\":\"$O/pa_$k.npz\"}" "pb={\"bundle\":\"$O/pb_$k.npz\"}"; done; done
  echo done > ../logs/pair_$k.all; done
while pgrep -f "v1g_trai[n].*runs/new1_p[ab]" > /dev/null; do sleep 10; done
$P - <<'P'
import json
nets = {'v42': 'v_42000', 'pa43': 'pa_43000', 'pa44': 'pa_44000', 'pb43': 'pb_43000', 'pb44': 'pb_44000'}
cond = {'weak offset x2': dict(stiff=[.3, .6], add=2), 'weak x +5': dict(stiff=[.3, .6], more=[[-2.5, 0., 0.], [2.5, 0., 0.]]), 'weak z -5': dict(stiff=[.3, .6], more=[[0., 0., 2.5], [0., 0., -2.5]]),
        'very weak': dict(stiff=[.25, .4]), 'ordinary': {}, 'low friction': dict(mu=[.17, .3])}
for s in (31, 32):
    json.dump({'m': 128, 'seed': s, 'mu': [.25, .45], 'groups': [{'name': f'{c} | {n}', 'nets': [[0, 's_39000'], [290, x]], **o} for c, o in cond.items() for n, x in nets.items()]}, open(f'/DATA/dexgym/wristobs/tmp/m2/c/pair_{s}.json', 'w'))
P
CARD=0 bash ../tmp/m2/c/croll2.sh pair_31 & CARD=1 bash ../tmp/m2/c/croll2.sh pair_32 & wait
echo done > ../logs/pair.all
