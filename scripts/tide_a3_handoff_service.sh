#!/usr/bin/env bash
# Resume the two-seed side study without changing either native training worker.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
area="$repo/.local/r3-k8-handoff-20261130"
rev=$(git -C "$repo" rev-parse HEAD)
tool=$(dirname "$(realpath "$(command -v maflow)")")
tool_rev=$("$repo/.venv-pilot-r3/bin/python" -B "$repo/scripts/freeze_maflow_client.py" "$tool")
release="$area/controllers/$rev-$tool_rev"
mkdir -p "$area/controllers"
if [[ ! -d $release ]]; then
    tmp=$(mktemp -d "$area/controllers/new-XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$repo" archive "$rev" scripts pilotlab | tar -x -C "$tmp"
    "$repo/.venv-pilot-r3/bin/python" -B "$repo/scripts/freeze_maflow_client.py" "$tool" --expected "$tool_rev" --copy "$tmp/maflow"
    mv -T "$tmp" "$release"
    trap - EXIT
fi
unit=tide-r3-k8-a3-20261130.service
if systemctl --user -q is-active "$unit"; then
    if systemctl --user show "$unit" -p ExecStart --value | grep -Fq -- "$release/"; then
        exit 0
    fi
    systemctl --user stop "$unit"
fi
python="$repo/.venv-pilot-r3/bin/python"
seconds=$("$python" -B -c 'import json,sys,time; print(max(1,int(json.load(open(sys.argv[1]))["deadline"]-time.time())+2400))' "$area/2026112001/plan.json")
systemd-run --user --unit="$unit" --slice=background.slice --service-type=exec --collect \
    --working-directory="$repo" --property="RuntimeMaxSec=$seconds" --property=Restart=on-failure --property=RestartSec=20 \
    --property="StandardOutput=append:$area/controller.log" --property="StandardError=append:$area/controller.log" \
    --setenv="TIDE_CLOUD_PROJECT_ROOT=$repo" --setenv="PATH=$release/maflow:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
    --setenv=TORCH_DEVICE_BACKEND_AUTOLOAD=0 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    "$python" -B -u "$release/scripts/tide_a3_handoff_study.py" watch
