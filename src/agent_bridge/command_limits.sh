# Read by every shell a bot starts (BASH_ENV, set by command_limits.py).
# Caps each process at 8 GB of data so one runaway command fails on its own
# instead of filling the container all bots share (TASK-3901). It is a soft
# limit: a command that really needs more runs `ulimit -Sd <kB>` first.
if [ "$(ulimit -Sd)" = unlimited ]; then ulimit -Sd 8388608 2>/dev/null || :; fi
