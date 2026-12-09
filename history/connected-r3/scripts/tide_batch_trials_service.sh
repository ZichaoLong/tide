#!/usr/bin/env bash
# Restart only the finite batch-study client. Allocated jobs own their workers.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
area=$(realpath "${1:?supply the directory containing controller-plan.json}")
python="$repo/.venv-pilot-r3/bin/python"
revision=$(git -C "$repo" rev-parse HEAD)
remaining=$("$python" -B -c 'import json,sys,time; print(max(1,int(json.load(open(sys.argv[1]))["campaign_deadline"]-time.time())+60))' "$area/controller-plan.json")
release="$area/releases/$revision"
mkdir -p "$area/releases"
if [[ ! -d $release ]]; then
    stage=$(mktemp -d "$area/releases/new-XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$repo" archive "$revision" scripts/tide_batch_trials_controller.py scripts/tide_batch_project_submit.py scripts/tide_portable.py | tar -x -C "$stage"
    mv -T "$stage" "$release"
    trap - EXIT
fi
unit=tide-batch-fragment-20261129.service
if systemctl --user -q is-active "$unit"; then
    if systemctl --user show "$unit" --property=ExecStart --value | grep -Fq -- "$release/scripts/tide_batch_trials_controller.py"; then
        exit 0
    fi
    systemctl --user stop "$unit"
fi
systemd-run --user --unit="$unit" --slice=background.slice --collect --working-directory="$repo" \
    --property="RuntimeMaxSec=$remaining" --property=Restart=on-failure --property=RestartSec=15 \
    --property="StandardOutput=append:$area/controller.log" --property="StandardError=append:$area/controller.log" \
    "$python" -B -u "$release/scripts/tide_batch_trials_controller.py" --area "$area"
