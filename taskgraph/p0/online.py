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


"""One matched, explicitly paid set of RPent trials and a CPU-only reader."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from taskgraph import online
from taskgraph.p0.protocol import measurements, save_json, validate, write_csv


def _worker(path, endpoint):
    from rpent.utils.daemon import ProcessDaemon

    row = json.loads((path / "design.json").read_text())["row"]
    start = ProcessDaemon.start

    def launch(daemon):
        if daemon.name == "robotwin_env_server":
            if Path(daemon.cmd[1]).name != "env_server.py":
                raise ValueError("Unexpected RoboTwin daemon command")
            daemon.cmd[1:2] = ["-m", "taskgraph.p0.server"]
            daemon.subprocess_env["TASKGRAPH_P0_TRIAL"] = str(path)
        return start(daemon)

    def advice():
        return (
            f"The requested right receiving band is {row['receiver']}. "
            f"Prefer the {row['recommended']} band for the first left grasp. "
            "Track the bands relative to the initially upright block. "
            "Keep the original action model instruction."
        )

    text = row["arm"] == "graph_text"
    argv = [
        "taskgraph.online",
        "--arm",
        "graph" if text else "base",
        "--seed",
        str(row["seed"]),
        "--output-dir",
        str(path / "rpent"),
        "--am-endpoint",
        endpoint,
    ]
    # Keep the original daemon owner and its cleanup. Only redirect its simulator child.
    with (
        patch.object(ProcessDaemon, "start", launch),
        patch.object(online, "graph_advice", advice),
        patch.object(sys, "argv", argv),
        patch.dict(os.environ, {"CELL_TIMEOUT_S": "1200"}),
    ):
        return online.main()


def verdict(path: Path) -> dict:
    """Read the archived native outcome, preserving null even when finish was called."""
    files = list((path / "rpent").rglob("task.json"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one saved RPent task under {path}, found {len(files)}"
        )
    doc = json.loads(files[0].read_text())
    task = doc.get("task") or doc
    result = task.get("result") or doc.get("result") or {}
    data = result.get("data") or {}
    native = data.get("environment_success")
    reason = (data.get("stop_info") or {}).get("reason") or task.get("stop_reason")
    stats = data.get("stats") or {}
    actions = files[0].parent / "actions.jsonl"
    predictions = files[0].parent / "predictions.jsonl"
    return {
        "planner_finish": data.get("finish_result") is not None,
        "vla_calls": sum(
            1 for line in predictions.read_text().splitlines() if line.strip()
        )
        if predictions.is_file()
        else None,
        "vla_actions": sum(
            json.loads(line).get("source") == "vla"
            for line in actions.read_text().splitlines()
            if line.strip()
        )
        if actions.is_file()
        else None,
        "native": native,
        "stop": reason,
        "task_file": str(files[0].relative_to(path)),
        "usage": {
            k: stats[k]
            for k in ("input_tokens", "output_tokens", "total_tokens", "cost_usd")
            if k in stats
        },
    }


def run_one(path: Path, endpoint: str) -> dict:
    """Start a fresh planner process for one arm and preserve timeouts and tool failures."""
    started = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "taskgraph.p0.online",
            str(path.resolve()),
            endpoint,
            "--allow-paid",
        ],
        check=False,
    )
    elapsed = time.monotonic() - started
    save_json(
        path / "process.json", {"returncode": proc.returncode, "seconds": elapsed}
    )
    if not (path / "progress.json").is_file():
        raise RuntimeError(
            f"No instrumented reset at {path}. Check robotwin_env_server.log and credentials"
        )
    progress = json.loads((path / "progress.json").read_text())
    result = verdict(path)
    if result["native"] is not True and not progress["first_failure"]:
        progress["first_failure"] = {
            "frame": progress["frames"] - 1,
            "action": progress["actions"],
            "stage": "policy",
            "reason": result["stop"] or "native_outcome_missing_or_false",
        }
    with (path / "events.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    event="end",
                    frame=progress["frames"] - 1,
                    action=progress["actions"],
                    first_failure=progress["first_failure"],
                    **result,
                )
            )
            + "\n"
        )
    return dict(
        **progress,
        **result,
        returncode=proc.returncode,
        seconds=elapsed,
        endpoint=endpoint,
        planner="qwen3.8-flash",
        memory=online.MEMORY_REV,
        max_tokens=16384,
        deadline_s=1200,
    )


def report(root: Path, expected: list[dict]) -> dict:
    """Validate all four arms before pairing interface hits and native verdicts."""
    rows = [json.loads((root / r["id"] / "trial.json").read_text()) for r in expected]
    validate(rows, expected)
    keys = (
        "endpoint",
        "memory",
        "planner",
        "max_tokens",
        "deadline_s",
        "step_limit",
        "instruction",
    )
    if len({tuple(r[k] for k in keys) for r in rows}) != 1:
        raise ValueError("Online instructions, endpoints or budgets differ")
    table = []
    for r in rows:
        if (r["commanded"] is None and r["prefix_actions"] != 0) or r[
            "prefix_actions"
        ] > r["actions"]:
            raise ValueError(f"Invalid intervention timing in {r['id']}")
        table.append(
            dict(
                **measurements(r),
                **{
                    k: r[k]
                    for k in (
                        "arm",
                        "order",
                        "prefix_actions",
                        "prefix_seconds",
                        "seconds",
                        "stop",
                        "returncode",
                        "task_file",
                        "planner_finish",
                        "vla_calls",
                        "vla_actions",
                        *keys,
                    )
                },
                usage=json.dumps(r["usage"]),
            )
        )
    arms = {r["arm"]: r for r in table}
    text = arms["graph_text"]
    direct = arms["graph_direct"]
    geometry = arms["geometry_direct"]
    if text["recommended"] != direct["commanded"]:
        raise ValueError("Unmatched recommendations in the text and direct conditions")
    summary = {
        "trials": len(rows),
        "seed": text["seed"],
        "receiver": text["receiver"],
        "same_direct_choice": direct["commanded"] == geometry["commanded"],
        "graph_text_hit": text["hit"],
        "graph_direct_hit": direct["hit"],
        "native": {k: r["native"] for k, r in arms.items()},
        "unknown_native": sum(r["native"] is None for r in rows),
        "nonzero_exits": sum(r["returncode"] != 0 for r in rows),
    }
    write_csv(root / "interface_pairs.csv", table)
    write_csv(root / "episodes.csv", table)
    save_json(root / "interface_summary.json", summary)
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[-1] != "--allow-paid":
        raise SystemExit("Use python -m taskgraph.p0 online --help")
    raise SystemExit(_worker(Path(sys.argv[1]), sys.argv[2]))
