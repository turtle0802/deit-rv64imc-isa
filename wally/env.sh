# env.sh - environment for running this project on CV-Wally.
# Usage: source wally/env.sh   (edit the two paths below if you installed elsewhere)
#
# Deliberately does NOT use cvw/setup.sh: that script picks ~/riscv automatically,
# where your patched Spike already lives, and would put Wally's own (unpatched) tools first in PATH.
export WALLY=${WALLY:-$HOME/cvw}
export RISCV=${RISCV:-$HOME/wally-tools}
export PATH=$WALLY/bin:$RISCV/bin:$HOME/.local/bin:$PATH
echo "WALLY=$WALLY  RISCV=$RISCV  verilator=$(command -v verilator)"
