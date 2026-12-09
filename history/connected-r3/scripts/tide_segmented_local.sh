#!/usr/bin/env bash
set -eo pipefail
area=$1 digest=$2 case_name=$3 rank=$4 generation=$5 ports=$6
source /usr/share/Modules/init/bash
module purge
module load ascend/dev-workspace-9.2.0
source "$PWD/.venv-pilot-r3/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HCCL_NPU_SOCKET_PORT_RANGE="$ports-$((ports + 23))"
export HCCL_HOST_SOCKET_PORT_RANGE="$((ports + 24))-$((ports + 47))"
exec python -B -u "$area/tide_segmented_worker.py" "$area" "$digest" "$case_name" "$rank" "$generation"
