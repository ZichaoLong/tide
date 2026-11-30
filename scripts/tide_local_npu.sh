#!/usr/bin/env bash
# Matching CANN libraries for the frozen project's local PyTorch interpreter.
set -eo pipefail
source /usr/share/Modules/init/bash
module purge
module load ascend/dev-workspace-9.2.0
exec "$@"
