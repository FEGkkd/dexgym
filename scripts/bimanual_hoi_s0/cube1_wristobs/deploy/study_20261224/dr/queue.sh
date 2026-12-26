# cells in order of value; new lines may be appended to queue.txt while it runs: RUN ITER GRIP SEEDS NAME
while pgrep -f "run.sh new1_h1 41000 1 32 base all_of[f]" > /dev/null; do sleep 1; done; n=0
while [ ! -e queue.stop ]; do n=$((n+1)); l=$(sed -n ${n}p queue.txt); [ -z "$l" ] && { n=$((n-1)); sleep 3; continue; }; bash run.sh $l; done
