#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/kermut-mpl-$USER"
python_bin="$HOME/conda/envs/gollum/bin/python"
if [[ $1 == pilot ]]; then
    dataset=$2
    task=${SLURM_ARRAY_TASK_ID:?}
    arms=(kermut_full kermut_constant_mean)
    set -- run "$dataset" --arm "${arms[task / 3]}" --seed "$((task % 3))" --beta 1
fi
exec "$python_bin" -u benchmarks/kermut/run.py "$@"
