# Usage: bash tree/debug/bench.sh <checkout> <tag> [mk_bench.py args]
# The megakernel step bench (tree/debug/mk_bench.py) of <checkout> on GPU 0 of the hold, with its own JIT cache
# (/var/tmp/$USER/bench_<tag>).
SRC=$1
TAG=$2
shift 2
export WORK_DIR=~/pear_work/wd LOCAL_DIR=/var/tmp/$USER/bench_$TAG
# shellcheck disable=SC1091
source "$SRC/scripts/gpu_process_variables.sh" "$WORK_DIR/envs/server"
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$SRC
cd "$SRC" && python "$(dirname "$0")/mk_bench.py" "$@"
