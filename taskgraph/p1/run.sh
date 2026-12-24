#!/usr/bin/env bash
# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Borrow an existing LingBot endpoint. Only "serve" starts the model process.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -x .venv-robotwin/bin/python ]]; then
    source .venv-robotwin/bin/activate
fi
export ROBOTWIN_ASSETS_PATH="${ROBOTWIN_ASSETS_PATH:-$HOME/.robotwin/assets}"
export LINGBOT_MODEL_PATH="${LINGBOT_MODEL_PATH:-$HOME/models/LingBot-VLA-RoboTwin-EEF-ckpt1500}"
mode=${1:-cpu}
root=${2:-logs/taskgraph/p1}
endpoint=${P1_ENDPOINT:-127.0.0.1:19286}
if [[ "$mode" == serve ]]; then
    export QWEN25_PATH="$LINGBOT_MODEL_PATH/qwen_base"
    if [[ -n "${VLA_GPU:-}" ]]; then export CUDA_VISIBLE_DEVICES="$VLA_GPU"; fi
    exec python3 -m components.models.lingbot.server \
        --model-path "$LINGBOT_MODEL_PATH" --norm-path "$LINGBOT_MODEL_PATH/norm_stats/robotwin_eef.json" \
        --lingbot-robot-config "${LINGBOT_ROBOT_CONFIG:-$LINGBOT_MODEL_PATH/configs/robot_configs/robotwin_eef.yaml}" \
        --port "${endpoint##*:}" --use-length 50
fi
case "$mode" in
    cpu|smoke|train|pilot|assembly|all) ;;
    *) echo "Usage: bash taskgraph/p1/run.sh [cpu|serve|smoke|train|pilot|assembly|all] [run-root]" >&2; exit 2 ;;
esac
mkdir -p "$root"
if [[ -n "${SIM_GPU:-}" ]]; then export CUDA_VISIBLE_DEVICES="$SIM_GPU"; fi
python3 -m unittest discover -s tests/unit_tests/tooling -p 'test_*taskgraph*.py' -v 2>&1 | tee "$root/tests.log"
python3 -m taskgraph.p1 build --out "$root/prior"
python3 -m taskgraph.p1 query --db "$root/prior/knowledge.sqlite" --task insert_block > "$root/insertion_query.json"
python3 -m taskgraph.p1 design --study pilot --scenes 5 > "$root/pilot_design.jsonl"
if [[ "$mode" == cpu ]]; then exit 0; fi

python3 - "$endpoint" <<'PY'
import os
import socket
import sys
import torch
from robotwin.assets import validate_root

if not torch.cuda.is_available():
    raise SystemExit("The RoboTwin simulator needs a CUDA device")
print("RoboTwin assets",validate_root(os.environ["ROBOTWIN_ASSETS_PATH"])["revision"])
host, port=sys.argv[1].rsplit(":",1)
try:
    with socket.create_connection((host,int(port)),timeout=5):
        print("LingBot endpoint",sys.argv[1])
except OSError as exc:
    raise SystemExit(f"Start LingBot with bash taskgraph/p1/run.sh serve, or set P1_ENDPOINT. {exc}")
PY

run_p1_study() {
    python3 -m taskgraph.p1 run --study "$1" --scenes "$2" --db "$root/$3/knowledge.sqlite" \
        --endpoint "$endpoint" --out "$root/$1" --control "${P1_CONTROL:-language}" \
        --max-actions "${P1_MAX_ACTIONS:-500}" --timeout "${P1_TIMEOUT:-1200}"
}
if [[ "$mode" == smoke || "$mode" == all ]]; then
    run_p1_study smoke 1 prior
fi
if [[ "$mode" == train || "$mode" == all ]]; then
    run_p1_study train 3 prior
    python3 -m taskgraph.p1 build --training "$root/train" --out "$root/trained"
fi
if [[ "$mode" == pilot || "$mode" == all ]]; then
    run_p1_study pilot 5 trained
fi
if [[ "$mode" == assembly ]]; then
    run_p1_study assembly 5 trained
fi
