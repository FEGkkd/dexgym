# start_fine.sh NAME FROM ITER [CARD]: SECOND STAGE OF THE RECIPE: new1_NAME goes on from new1_FROM's checkpoint ITER with a quarter of the actor's learning rate and the same ranges (all ramps are over by then).
# Why (2026-12-25): at the full rate the policy from zero stays at 95 to 99 % in the training simulation, but in the two-arm exam neighbouring checkpoints jump between 25 and 40 of 64;
# the mean of three of them (weights) gets 46. The earlier long line of trainings also ran at a quarter of the rate in its last stages.
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; F=${3:?iteration}; C=/DATA/dexgym/wristobs/$R/new1_$2/checkpoint_$(printf %05d $F).pt; [ -s $C ] || { echo "no $C"; exit 2; }
export WARM=$C WM_ONLY_UNTIL=$((F+150)) DEXGYM_FRESH_RESETS=1 END=${END:-$((F+7000))} EXTRA_ARGS="--actor-lr-scale ${LR:-0.25}"
exec bash start_base.sh new1_$1 ${4:-0}
