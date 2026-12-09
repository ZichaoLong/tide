#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
area=$(realpath "${1:?supply the frozen segmented study directory}")
rev=$(git -C "$repo" rev-parse HEAD)
release="$area/releases/$rev"
mkdir -p "$area/releases"
if [[ ! -d $release ]]; then
    tmp=$(mktemp -d "$area/releases/.install-XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$repo" archive "$rev" scripts pilotlab | tar -x -C "$tmp"
    mv -T "$tmp" "$release"
    trap - EXIT
fi
unit=tide-r3-segmented-20261129.service
program="$release/scripts/tide_segmented_study.py"
arguments=(--area "$area")
config="$area/plan.json"
if [[ ${2:-} == --cloud ]]; then
    unit=tide-r3-calibration-20261130.service
    program="$release/scripts/tide_calibration.py"
    arguments=(serve --area "$area")
    config="$area/config.json"
fi
if systemctl --user -q is-active "$unit"; then
    if systemctl --user show "$unit" -p ExecStart --value | grep -Fq -- "$program"; then
        exit 0
    fi
    systemctl --user stop "$unit"
fi
python="$repo/.venv-pilot-r3/bin/python"
seconds=$("$python" -B -c 'import json,time,sys; print(max(1,int(json.load(open(sys.argv[1]))["deadline"]-time.time())+120))' "$config")
systemd-run --user --collect --service-type=exec --unit="$unit" --slice=background.slice --working-directory="$repo" \
    --setenv="TIDE_CLOUD_PROJECT_ROOT=$repo" --setenv="PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
    --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=1 --setenv=TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --property="RuntimeMaxSec=$seconds" --property=Restart=on-failure --property=RestartSec=15 \
    --property="StandardOutput=append:$area/controller.log" --property="StandardError=append:$area/controller.log" \
    "$python" -B -u "$program" "${arguments[@]}"
