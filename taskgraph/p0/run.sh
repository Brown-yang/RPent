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


# Run the CPU checks, the six-trial smoke test, or the scripted development study.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-smoke}
case "$mode" in
    cpu|smoke|dev) ;;
    *) echo "Usage: bash taskgraph/p0/run.sh [cpu|smoke|dev] [output-dir]" >&2; exit 2 ;;
esac
if [[ -x .venv-robotwin/bin/python ]]; then
    source .venv-robotwin/bin/activate
fi
export ROBOTWIN_ASSETS_PATH="${ROBOTWIN_ASSETS_PATH:-$HOME/.robotwin/assets}"
run_dir=${2:-logs/taskgraph/p0-$mode}
mkdir -p "$run_dir"
echo "Output $run_dir"
{
    git rev-parse HEAD
    python3 -m unittest discover -s tests/unit_tests/tooling -p 'test_*taskgraph*.py' -v || exit 1
    test "$(python3 -m taskgraph.run dry --batch | wc -l)" -eq 15 || exit 1
    test "$(python3 -m taskgraph.handover design --scenes 40 | wc -l)" -eq 160 || exit 1
    python3 -m taskgraph.p0 design --suite passage --scenes 12 > "$run_dir/passage.jsonl"
    test "$(wc -l < "$run_dir/passage.jsonl")" -eq 144 || exit 1
    python3 -m taskgraph.p0 design --suite online
} 2>&1 | tee -a "$run_dir/release.log"

if [[ "$mode" == cpu ]]; then
    exit 0
fi
python3 - <<'PY'
import os
import cv2
import torch
from robotwin.assets import validate_root

if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for RoboTwin planning")
print("GPU", torch.cuda.get_device_name(0), "OpenCV", cv2.__version__)
print("Robot assets", validate_root(os.environ["ROBOTWIN_ASSETS_PATH"])["revision"])
PY
if [[ "$mode" == smoke ]]; then
    python3 -m taskgraph.handover simulate --start 220000 --scenes 1 --out "$run_dir/r1"
    python3 -m taskgraph.handover report --start 220000 --scenes 1 --out "$run_dir/r1" > "$run_dir/smoke.json"
    python3 -m taskgraph.p0 simulate --suite contact --scenes 1 --out "$run_dir/contact"
else
    python3 -m taskgraph.p0 simulate --suite all --scenes 12 --out "$run_dir/study"
fi
