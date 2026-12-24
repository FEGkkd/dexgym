# [KS="45000 ..."] watch_fa.sh base | fa | fb | fc: new1_fa (or new1_fb) as ONE network against its start v42000, at 43000, 44000, ... Rule fixed 2026-12-24 21:35, before any result:
#  set of 2 seeds x 128 robots: the 4 weak-hand conditions, ordinary, low friction, and two new ones: "clamp" (skin 0-1, contact 0-3 mm earlier, strength 0.5-1.5) and "clamp strong" (hard skin, 3 mm earlier).
#  Better than v42000 = more successes in all eight together (paired p < 0.05), no single condition more than 13 of 256 below it, and in the MuJoCo exams (0.7 and 1 x friction, seeds 32 and 40) not more than 6 of 128 fewer.
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; P=/DATA/dexgym/venv/bin/python; S=scripts/bimanual_hoi_s0/cube1_wristobs; D=artifacts/cube_new1/deploy; R=artifacts/cube_new1/runs
mk() { $P - "$@" <<'P'
import json, sys
tag, net, label, s = sys.argv[1:]; w = [.3, .6]
c = {'weak offset x2': dict(stiff=w, add=2), 'weak x +5': dict(stiff=w, more=[[-2.5, 0., 0.], [2.5, 0., 0.]]), 'weak z -5': dict(stiff=w, more=[[0., 0., 2.5], [0., 0., -2.5]]), 'very weak': dict(stiff=[.25, .4]), 'ordinary': {}, 'low friction': dict(mu=[.17, .3]),
     'clamp': dict(hard=[0, 1], closer=[0, 3], stiff=[.5, 1.5]), 'clamp strong': dict(hard=[1, 1], closer=[3, 3])}
json.dump({'m': 128, 'seed': int(s), 'mu': [.25, .45], 'groups': [{'name': f'{x} | {label}', 'nets': [[0, net]], **o} for x, o in c.items()]}, open(f'/DATA/dexgym/wristobs/tmp/m2/c/{tag}_{s}.json', 'w'))
P
}
export XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3" ARENA=6 CARD=0
for s in 51 52; do mk fa_v42 v_42000 v42 $s; [ -e ../tmp/m2/c/fa_v42_$s.npz ] || bash ../tmp/m2/c/croll2.sh fa_v42_$s; done; echo done > ../logs/fa_v42.hard; V=${1:-base}; [ $V != base ] || exit 0
for k in ${KS:-43000 44000 45000 46000 47000 48000}; do A=$R/new1_$V/checkpoint_$k.actor.pt; B=$D/new1_${V}_${k}_low.npz
  while [ ! -s $A ]; do sleep 10; done; sleep 5; [ -s $B ] || bash $S/sim2sim/run.sh ../deploy/swap_net.py $D/n15_s3_a.npz $A $B > ../logs/${V}_export_$k.log 2>&1
  for s in 51 52; do mk ${V}_$k ${V}_$k $V $s; bash ../tmp/m2/c/croll2.sh ${V}_${k}_$s; done; echo done > ../logs/${V}_$k.hard
  for z in 32 40; do for g in 0.7 1; do MAXJ=${MAXJ:-10} bash ../tmp/why/whysim.sh ${V}_${k}_x${g}_$z $D/new1_h1_41000_low.npz 714 $g $z 8 "$V={\"bundle\":\"$B\"}"; done; done; echo done > ../logs/${V}_$k.all; done
