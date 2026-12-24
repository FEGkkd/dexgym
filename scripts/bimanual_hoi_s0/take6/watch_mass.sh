# The large exam of every saved policy of RUN as soon as it is written (card 1, beside the training).  One line per policy in exams/mass.log
# usage (training machine): REF=turn ARCH=robot|B nohup setsid bash watch_mass.sh RUN ITER... &     KINDS="checkpoint average"
cd /DATA/dexgym/take6; s=code/scripts/bimanual_hoi_s0/take6; R=code/artifacts/cube_take6/runs/$1; run=$1; shift
for it in "$@"; do i=$(printf %05d $it); f=$R/checkpoint_$i.actor.pt
  until [ -s $f ]; do pgrep -f "[o]utput $PWD/$R " > /dev/null || [ -s $f ] || { echo "$(date +%H:%M) $run stopped before $it" >> logs/mass.log; exit 2; }; sleep 15; done; sleep 3
  a=(); for k in ${KINDS:-checkpoint}; do a+=(artifacts/cube_take6/runs/$run/${k}_$i.actor.pt); done
  CARD=1 nice -n 10 bash $s/remote.sh bash scripts/bimanual_hoi_s0/take6/mass.sh ${run}_$i "${a[@]}" ${OPTIONS:-} 2>&1 | tee logs/mass_${run}_$i.log | grep "^MASS" | sed "s/^/$(date +%H:%M) /" >> logs/mass.log || echo "$(date +%H:%M) $run $it failed" >> logs/mass.log
done
