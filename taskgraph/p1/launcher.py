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

"""Run one fresh RoboTwin process per assignment, with a read-only graph snapshot."""

import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from taskgraph.p0.protocol import save_json
from taskgraph.p1 import agent, runtime, study


def reader(path: Path) -> sqlite3.Connection:
    """Open an existing graph without creating, updating or learning from pilot data."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _worker(folder):
    import cv2

    manifest = json.loads((folder.parent / "manifest.json").read_text())
    spec = json.loads((folder / "assignment.json").read_text())
    database = folder.parent / "knowledge.sqlite"
    if study.digest(database) != manifest["graph_sha256"]:
        raise ValueError("The graph changed after the study was frozen")
    with (
        closing(reader(database)) as db,
        runtime.connect(spec, folder) as (world, model, revision),
    ):
        if db.execute(
            "SELECT 1 FROM trials WHERE initial=? OR (task=? AND seed=?)",
            (world.initial, spec["task"], spec["seed"]),
        ).fetchone():
            raise ValueError("Scene overlaps with graph training evidence")
        t0 = time.time()
        reset = {
            "initial": world.initial,
            "asset_revision": revision,
            "instruction": world.instruction,
            "donor_arm": world.donor,
            "started": t0,
            "receiver_request": agent.request(
                spec["task"], world.state, spec["receiver"]
            ),
        }
        save_json(folder / "reset.json", reset)
        planner = runtime.qwen if spec["planner"] == "qwen" else None
        outcome = agent.execute(db, spec, world, model, folder, planner)
    video = cv2.VideoCapture(str(folder / "rollout.mp4"))
    try:
        if (
            not video.isOpened()
            or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != outcome["frames"]
        ):
            raise ValueError("Video and action frame counts differ")
    finally:
        video.release()
    save_json(
        folder / "trial.json",
        {
            **reset,
            **outcome,
            "files": study.evidence_hashes(folder),
            "run": manifest["run"],
            "spec": spec,
        },
    )


def _timeout(folder, spec, manifest):
    reset = json.loads((folder / "reset.json").read_text())
    marker = {"stage": "planning", "action": 0}
    calls = 0
    for path in (folder / "decisions.jsonl", folder / "events.jsonl"):
        if path.is_file():
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    event = json.loads(line)
                    calls += int(event.get("event") == "call_lingbot")
                    if event["action"] >= marker["action"]:
                        marker = event
    failure = {
        "stage": marker["stage"],
        "action": marker["action"],
        "reason": "timeout",
    }
    result = {
        **reset,
        "spec": spec,
        "run": manifest["run"],
        "stop": "timeout",
        "seconds": time.time() - reset["started"],
        "goal": False,
        "native": None,
        "grasp": None,
        "handoff": None,
        "measured": None,
        "held": None,
        "received": None,
        "abstention": None,
        "bound_receiver": None,
        "recommended": None,
        "first_close": None,
        "first_failure": failure,
        "actions": marker["action"],
        "vla_calls": calls,
        "query_seconds": None,
        "retries": None,
        "adjusted": None,
    }
    save_json(folder / "trial.json", result)


def _one(folder, spec, manifest):
    start = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-m", "taskgraph.p1.launcher", str(folder.resolve())],
        start_new_session=True,
    )
    try:
        while proc.poll() is None:
            reset = folder / "reset.json"
            expired = (
                (time.time() - reset.stat().st_mtime > spec["timeout"])
                if reset.is_file()
                else time.monotonic() - start > 900
            )
            if expired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                if (folder / "trial.json").is_file():
                    return
                if not reset.exists():
                    raise TimeoutError(f"Startup failed before reset at {folder}")
                _timeout(folder, spec, manifest)
                return
            time.sleep(0.25)
        if proc.returncode != 0 or not (folder / "trial.json").exists():
            raise RuntimeError(
                f"Incomplete simulator run at {folder}. See the worker error above"
            )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def launch(
    root: Path, database: Path, kind: str, scenes: int, mode: str, settings: dict
) -> dict:
    """Freeze an experiment, resume completed assignments and reject mixed budgets."""
    import fcntl
    import shutil

    rows = study.design(kind, scenes, mode)
    root.mkdir(parents=True, exist_ok=True)
    code = sorted(Path(__file__).parent.glob("*.py"))
    manifest = {
        "kind": kind,
        "scenes": scenes,
        "mode": mode,
        "settings": settings,
        "rows": rows,
        "graph_sha256": study.digest(database),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "code": {p.name: study.digest(p) for p in code},
    }
    manifest["run"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = root / "manifest.json"
        frozen = root / "knowledge.sqlite"
        if plan.is_file():
            if (
                json.loads(plan.read_text()) != manifest
                or study.digest(frozen) != manifest["graph_sha256"]
            ):
                raise ValueError(
                    "Changed graph, commit or budget. Choose a fresh run directory"
                )
        else:
            if frozen.exists():
                raise FileExistsError(
                    "Use an output directory separate from the graph build"
                )
            shutil.copyfile(database, frozen)
            save_json(plan, manifest)
        for i, row in enumerate(rows, 1):
            path = root / row["id"]
            spec = {**row, **settings}
            if (path / "trial.json").is_file():
                saved = json.loads((path / "trial.json").read_text())
                if saved["spec"] != spec or saved["run"] != manifest["run"]:
                    raise ValueError(f"Conflicting result at {path}")
                continue
            if path.exists():
                if spec["planner"] == "qwen":
                    raise RuntimeError(
                        f"Review API usage and move the interrupted trial aside before retrying {path}"
                    )
                path.rename(root / f"incomplete_{row['id']}_{time.time_ns()}")
            path.mkdir()
            save_json(path / "assignment.json", spec)
            print(f"[{i}/{len(rows)}] {row['id']}", flush=True)
            _one(path, spec, manifest)
            result = json.loads((path / "trial.json").read_text())
            if result["stop"] == "timeout" and kind == "train":
                raise TimeoutError(
                    f"Training timed out at {path}. Inspect the run before retrying"
                )
    return study.report(root)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
