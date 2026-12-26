i=$(stat -c %i /DATA/dexgym/wristobs/tmp/sim.lock); grep ":$i " /proc/locks
for p in $(fuser /DATA/dexgym/wristobs/tmp/sim.lock 2>/dev/null); do c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null | cut -c1-120); case "$c" in *runtime.py*) ;; *) echo "$p $(ps -o etimes=,ppid=,stat=,wchan:20= -p $p) $c";; esac; done
