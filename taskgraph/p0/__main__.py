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


"""Plan, collect and compare P0 interventions in the TaskGraph fork."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from taskgraph import handover
from taskgraph.online import frozen_choices
from taskgraph.p0 import online, protocol, sim


def _version():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.glob("p0/*.py")) + [
        root / p
        for p in ("handover.py", "knowledge.py", "online.py", "results/scripted.csv")
    ]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _environment():
    packages = {}
    for pkg in ("rlinf-robotwin-runtime", "nvidia-curobo", "sapien", "torch", "numpy"):
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    patches = {}
    for name, rel in (
        ("rlinf-robotwin-runtime", "robotwin/envs/_base_task.py"),
        ("rlinf-robotwin-runtime", "robotwin/envs/robot/planner.py"),
        ("nvidia-curobo", "curobo/wrap/reacher/motion_gen.py"),
    ):
        if packages[name]:
            file = Path(metadata.distribution(name).locate_file(rel))
            if file.is_file():
                patches[rel] = hashlib.sha256(file.read_bytes()).hexdigest()
    return {
        "runtime_hashes": patches,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "packages": packages,
        "python": sys.version.split()[0],
    }


def _check_stream(path, row, *, video_check=True):
    count = 0
    last = None
    with (path / "events.jsonl").open() as source:
        for line in source:
            last = json.loads(line)
            if last["event"] == "reset" and (
                last["trial"]["id"] != row["id"]
                or last["init_hash"] != row["init_hash"]
            ):
                raise ValueError(f"Wrong reset in {path}")
            if last["event"] == "frame":
                if last["frame"] != count:
                    raise ValueError(f"Frame gap under {path}")
                count += 1
    if (
        not count
        or last["event"] != "end"
        or count != row["frames"]
        or last["native"] is not row["native"]
    ):
        raise ValueError(f"Incomplete event stream under {path}")
    if video_check and row["suite"] != "online":
        import cv2

        video = cv2.VideoCapture(str(path / "trial.mp4"))
        try:
            if (
                not video.isOpened()
                or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != count
            ):
                raise ValueError(f"Unmatched movie at {path}")
        finally:
            video.release()


def collect(root: Path, rows: list[dict], endpoint: str | None = None) -> None:
    """Lock each run to a design. Skip complete trials and preserve interrupted evidence."""
    root.mkdir(parents=True, exist_ok=True)
    version = _version()
    env = _environment()
    manifest = {"rows": rows, "version": version, "env": env, "endpoint": endpoint}
    plan = root / "manifest.json"
    if plan.exists():
        if json.loads(plan.read_text()) != manifest:
            raise ValueError(
                f"Plan, code or environment changed. Use a new output path instead of {root}"
            )
    else:
        protocol.save_json(plan, manifest)
        shutil.copyfile(
            Path(__file__).resolve().parents[1] / "experiments" / "checklist.csv",
            root / "checklist.csv",
        )
    for i, row in enumerate(rows, 1):
        path = root / row["id"]
        trial = path / "trial.json"
        spec = {"row": row, "version": version, "attempt_id": time.time_ns()}
        if trial.is_file():
            saved = json.loads(trial.read_text())
            if saved["version"] != version or any(
                saved[k] != v for k, v in row.items()
            ):
                raise ValueError(f"Unexpected result at {path}")
            _check_stream(path, saved)
            continue
        if path.exists():
            if endpoint is not None:
                raise RuntimeError(
                    f"Review interrupted paid trial at {path} before moving it aside"
                )
            path.rename(root / f"incomplete_{row['id']}_{time.time_ns()}")
        path.mkdir()
        protocol.save_json(path / "design.json", spec)
        print(f"[{i}/{len(rows)}] {row['id']}", flush=True)
        start = time.monotonic()
        if endpoint is None:
            record = handover._simulate(row, trial, recorder=sim.record_trial)
        else:
            record = {**row, **online.run_one(path, endpoint)}
        record.setdefault("seconds", time.monotonic() - start)
        record["attempt_id"] = spec["attempt_id"]
        record["version"] = version
        _check_stream(path, record)
        protocol.save_json(trial, record)


def main() -> None:
    """Parse a single P0 command, keeping designs and reports CPU-only."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    design = sub.add_parser(
        "design", help="print a deterministic JSONL design without running it"
    )
    design.add_argument(
        "--suite", choices=(*protocol.CONDITIONS, "all", "online"), default="passage"
    )
    design.add_argument("--scenes", type=int, default=1)
    run = sub.add_parser(
        "simulate", help="collect a matched scripted study and report it"
    )
    run.add_argument(
        "--suite", choices=(*protocol.CONDITIONS, "all"), default="contact"
    )
    run.add_argument("--scenes", type=int, default=1)
    paid = sub.add_parser(
        "online", help="run one four-arm paid comparison with a live LingBot endpoint"
    )
    for cmd in (design, paid):
        cmd.add_argument(
            "--seed", type=int, choices=range(100001, 100006), default=100001
        )
        cmd.add_argument(
            "--receiver", choices=tuple(protocol.GEOMETRY), default=protocol.RECEIVER
        )
    paid.add_argument("--am-endpoint", default="127.0.0.1:19286")
    paid.add_argument(
        "--allow-paid",
        action="store_true",
        required=True,
        help="authorize four API-backed trials",
    )
    report = sub.add_parser(
        "report", help="rebuild CPU tables for an entire saved plan"
    )
    for cmd in (run, paid, report):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "report":
        plan = json.loads((args.out / "manifest.json").read_text())
        rows = plan["rows"]

        live = rows[0]["suite"] == "online"
        if live:
            expected = protocol.online_design(
                rows[0]["seed"], rows[0]["receiver"], frozen_choices()
            )
        else:
            suites = {r["suite"] for r in rows}
            expected = protocol.design(
                "all" if len(suites) > 1 else rows[0]["suite"],
                len({r["seed"] for r in rows}),
            )
        if rows != expected:
            parser.error("Saved study differs from the frozen design")
        for row in rows:
            path = args.out / row["id"]
            record = json.loads((path / "trial.json").read_text())
            if record["version"] != plan["version"]:
                parser.error("Result version differs from plan")
            _check_stream(path, record, video_check=False)
    else:
        live = args.mode == "online" or args.suite == "online"
        if live:
            rows = protocol.online_design(args.seed, args.receiver, frozen_choices())
        else:
            rows = protocol.design(args.suite, args.scenes)
        if args.mode == "design":
            for row in rows:
                print(json.dumps(row))
            return
        if live and not all(
            os.environ.get(k) for k in ("DASHSCOPE_API_KEY", "ROBOTWIN_ASSETS_PATH")
        ):
            parser.error(
                "Export DASHSCOPE_API_KEY and ROBOTWIN_ASSETS_PATH before paid runs"
            )
        import fcntl

        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            collect(args.out, rows, args.am_endpoint if live else None)
    summary = (online.report if live else protocol.report)(args.out, rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
