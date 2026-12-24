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

"""Build, inspect and run P1 TaskGraph experiments from an RPent checkout."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from taskgraph.p1 import graph, launcher, study
from taskgraph.run import REV


def main() -> None:
    """Keep CPU inspection independent of simulator and model packages."""
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build", help="build a new training-only knowledge graph"
    )
    build.add_argument(
        "--training", type=Path, help="completed independent P1 training folder"
    )
    plan = commands.add_parser(
        "design", help="preview the assigned task/seed/method cells"
    )
    run = commands.add_parser("run", help="start the real simulator and LingBot client")
    report = commands.add_parser(
        "report", help="rebuild validated paired outcome tables"
    )
    ask = commands.add_parser("query", help="explain the decision for a task")
    inspect = commands.add_parser(
        "trace", help="retrieve a cited trial and optional indexed frame"
    )
    for p in (build, run, report):
        p.add_argument("--out", type=Path, required=True)
    for p in (ask, inspect, run):
        p.add_argument("--db", type=Path, required=True)
    for p in (plan, run):
        p.add_argument(
            "--study", choices=("smoke", "train", "pilot", "assembly"), default="smoke"
        )
        p.add_argument("--scenes", type=int, default=1)
        p.add_argument("--mode", choices=("external", "predicted"), default="external")
    for p in (ask, run):
        p.add_argument("--minimum", type=int, default=3)
    ask.add_argument("--task", choices=tuple(graph.OBJECTS), default=graph.BLOCK)
    ask.add_argument("--receiver", choices=("low", "high", "zone_a", "zone_b"))
    ask.add_argument("--method", choices=study.METHODS, default="graph")
    ask.add_argument("--blocked", nargs="*", default=[])
    inspect.add_argument("--id", required=True, help="evidence ID from a graph query")
    inspect.add_argument("--frame", type=int)
    run.add_argument("--endpoint", default="127.0.0.1:19286")
    run.add_argument(
        "--checkpoint",
        default=os.environ.get("P1_CHECKPOINT", REV),
        help="declared revision of the deployed checkpoint",
    )
    run.add_argument("--planner", choices=("structured", "qwen"), default="structured")
    run.add_argument("--allow-paid", action="store_true")
    run.add_argument("--control", choices=("language", "axis"), default="language")
    run.add_argument("--horizon", type=int, default=10)
    run.add_argument("--max-actions", type=int, default=500)
    run.add_argument("--retries", type=int, default=1)
    run.add_argument("--timeout", type=int, default=1200)
    a = cli.parse_args()
    if a.command == "design":
        for spec in study.design(a.study, a.scenes, a.mode):
            print(json.dumps(spec))
        return
    if a.command == "build":
        result = study.build(a.out, a.training)
    elif a.command == "report":
        result = study.report(a.out)
    elif a.command in ("query", "trace"):
        with closing(launcher.reader(a.db)) as db:
            if a.command == "query":
                if set(a.blocked) - set(graph.BANDS[graph.OBJECTS[a.task]]):
                    cli.error("Unknown blocked contact zone")
                result = graph.query(
                    db,
                    a.task,
                    a.receiver,
                    method=a.method,
                    minimum=a.minimum,
                    blocked=dict.fromkeys(a.blocked, "blocked_by_scene"),
                )
            else:
                db.row_factory = sqlite3.Row
                row = db.execute("SELECT * FROM trials WHERE id=?", (a.id,)).fetchone()
                if not row:
                    cli.error("No matching training trial")
                result = dict(row)
                result["provenance"] = json.loads(result["provenance"])
                if a.frame is not None:
                    frame = db.execute(
                        "SELECT * FROM events WHERE trial=? AND frame=?",
                        (a.id, a.frame),
                    ).fetchone()
                    if not frame:
                        cli.error(
                            "No indexed pose at this frame. Historical summaries have frame ranges only"
                        )
                    result["event"] = dict(frame)
    else:
        if (
            min(a.max_actions, a.timeout, a.minimum) < 1
            or a.retries < 0
            or not 1 <= a.horizon <= 50
        ):
            cli.error(
                "Use positive budgets, a 1-50 action horizon and nonnegative retries"
            )
        if a.planner == "qwen" and (
            not a.allow_paid or not os.environ.get("DASHSCOPE_API_KEY")
        ):
            cli.error(
                "Qwen sends head views to DashScope. Set DASHSCOPE_API_KEY and pass --allow-paid"
            )
        if a.study == "train" and a.planner != "structured":
            cli.error("Use the structured controller for the assigned training probes")
        if (
            ":" not in a.endpoint
            or not a.endpoint.rsplit(":", 1)[1].isdigit()
            or "@" in a.endpoint
            or "/" in a.endpoint
        ):
            cli.error("Expected a LingBot host:port without credentials")
        os.environ.setdefault(
            "ROBOTWIN_ASSETS_PATH", str(Path.home() / ".robotwin/assets")
        )
        settings = {
            k: getattr(a, k)
            for k in (
                "endpoint",
                "checkpoint",
                "planner",
                "control",
                "max_actions",
                "horizon",
                "minimum",
                "retries",
                "timeout",
            )
        }
        result = launcher.launch(a.out, a.db, a.study, a.scenes, a.mode, settings)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
