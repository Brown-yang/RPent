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

"""Run one handover_block prompt comparison against an existing LingBot endpoint."""

import argparse
import csv
import os
import sqlite3
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from taskgraph import knowledge

MEMORY_REV = "da70381c8b105a191d353acf9f5fcb095f89b5c8"
TRIALS = Path(__file__).parent / "results" / "scripted.csv"


def frozen_choices() -> dict[str, str]:
    """Rebuild the frozen recommendation from the 24 training rows only."""
    trials = []
    with TRIALS.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] != "train":
                continue
            trial = {**row, "seed": int(row["seed"])}
            for key in ("grasp", "handoff", "goal"):
                trial[key] = {"True": True, "False": False}[row[key]]
            trials.append(trial)
    if len(trials) != 24 or {t["seed"] for t in trials} != set(range(220000, 220006)):
        raise ValueError("Expected four training trials per seed from 220000 to 220005")
    choices = {}
    with closing(sqlite3.connect(":memory:")) as db:
        knowledge.initialize(db)
        knowledge.ingest(db, trials, "train")
        for receiver in ("low", "high"):
            donor = knowledge.recommend(db, receiver)["donor"]
            if donor is None:
                raise ValueError(f"No supported donor band for receiver {receiver}")
            choices[receiver] = donor
    return choices


def graph_advice() -> str:
    """Render the historical two-rule prompt in its original order."""
    notes = [
        "Grasp advice from scripted transfer trials. Low and high denote contact bands "
        "on the block in its initial upright pose. Track the bands as the block moves."
    ]
    for receiver, donor in frozen_choices().items():
        notes.append(
            f"If the right gripper will receive on the {receiver} band, "
            f"prefer the {donor} band for the left grasp."
        )
    notes.append(
        "Use observations to judge feasibility. Keep the original task instruction "
        "for the action model."
    )
    return " ".join(notes)


def _optional_fields(schema: dict) -> dict:
    """Represent optional numeric fields as omittable for DashScope."""
    schema = deepcopy(schema)
    for name, field in schema.get("properties", {}).items():
        kind = field.get("type")
        if name in schema.get("required", []) or kind not in (
            ["integer", "null"],
            ["array", "null"],
            ["number", "null"],
        ):
            continue
        field["type"] = kind[0]
        field["description"] = (
            field.get("description", "")
            + f" Omit if absent. Use a JSON {kind[0]} without quotes."
        ).strip()
        if field.get("default") is None:
            field.pop("default", None)
    return schema


def main() -> int:
    """Launch the experimental Qwen adapter for one official handover seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("base", "graph"), required=True)
    parser.add_argument(
        "--seed", type=int, choices=range(100001, 100006), required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--am-endpoint", default="127.0.0.1:19286")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Expected a new output directory, found {args.output_dir}")
    if not os.environ.get("DASHSCOPE_API_KEY"):
        parser.error("Set DASHSCOPE_API_KEY before starting a paid online run")

    from pydantic_ai.models.openai import OpenAIChatModel

    from robots.robotwin import robot_spec
    from robots.robotwin.env_client import RoboTwinEnvClient
    from rpent.cli.main import main as rpent_main

    original_map = OpenAIChatModel._map_tool_definition
    original_prompt = robot_spec.system_prompt
    advice = graph_advice() if args.arm == "graph" else None

    def map_tool(self, f, model_settings):
        wire = original_map(self, f, model_settings)
        wire["function"]["parameters"] = _optional_fields(
            wire["function"]["parameters"]
        )
        return wire

    def system_prompt(variables=None):
        base = original_prompt(variables)
        if advice is None:
            return base
        return {**base, "TASKGRAPH CONTACT ADVICE": advice}

    env = {
        "OPENAI_API_KEY": os.environ["DASHSCOPE_API_KEY"],
        "OPENAI_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }
    argv = [
        "rpent",
        "--robot",
        "robotwin",
        "--task-name",
        "handover_block",
        "--task-config",
        "demo_randomized",
        "--seed",
        str(args.seed),
        "--planner",
        "api",
        "--model",
        "openai-chat:qwen3.8-flash",
        "--memory-repo",
        f"RLinf/RPent-memory@{MEMORY_REV}",
        "--env-cuda-device",
        "0",
        "--am-endpoint",
        args.am_endpoint,
        "--record-trajectory",
        "--output-dir",
        str(args.output_dir),
        "--max-tokens",
        "16384",
    ]
    # Limit adapter changes to this CLI invocation. Keep the planner deadline intact.
    with (
        patch.dict(os.environ, env),
        patch.object(sys, "argv", argv),
        patch.object(
            RoboTwinEnvClient,
            "_TIMEOUT_S",
            {**RoboTwinEnvClient._TIMEOUT_S, "env.reset": 600.0},
        ),
        patch.object(OpenAIChatModel, "_map_tool_definition", map_tool),
        patch.object(robot_spec, "system_prompt", system_prompt),
    ):
        return rpent_main()


if __name__ == "__main__":
    raise SystemExit(main())
