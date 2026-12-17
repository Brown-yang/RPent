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

"""Run RoboTwin baselines in this checkout and index all available outcomes."""

import argparse
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "components/sim/robotwin/eval/demo_randomized.json"
VENV = ROOT / ".venv-robotwin"
WEIGHTS = "RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500"
REV = "e727b46cd220b66981ea4d2fd9ba84adc189e2cc"
TASKS = ("handover_block", "handover_mic", "stack_blocks_two")
RUNS = ROOT / "logs/taskgraph"


def _env() -> dict[str, str]:
    return dict(
        os.environ,
        VIRTUAL_ENV=str(VENV),
        PATH=f"{VENV}/bin:{os.environ['PATH']}",
        ROBOTWIN_ASSETS_PATH=os.getenv(
            "ROBOTWIN_ASSETS_PATH", str(Path.home() / ".robotwin/assets")
        ),
        LINGBOT_MODEL_PATH=os.getenv(
            "LINGBOT_MODEL_PATH", str(Path.home() / "models" / WEIGHTS.split("/")[-1])
        ),
    )


def _run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, env=_env(), check=True)


def _setup() -> None:
    for command in ("nvcc", "nvidia-smi", "uv"):
        subprocess.run(
            [command, "--version"] if command != "nvidia-smi" else [command], check=True
        )
    subprocess.run(
        ["bash", "rpent-install.sh", "install", "robot-robotwin", "--venv", VENV.name],
        cwd=ROOT,
        check=True,
    )
    _run("robotwin-download-assets", "--output", _env()["ROBOTWIN_ASSETS_PATH"])
    _run(
        "hf",
        "download",
        WEIGHTS,
        "--revision",
        REV,
        "--local-dir",
        _env()["LINGBOT_MODEL_PATH"],
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "installed.txt").open("w") as output:
        subprocess.run(
            ["uv", "pip", "freeze", "--python", str(VENV / "bin/python")],
            check=True,
            stdout=output,
        )


def select(task: str, seed: int | None, batch: bool = False) -> list[tuple[str, int]]:
    """Read only validated scene IDs from the checked-out suite."""
    tasks = json.loads(SUITE.read_text())["tasks"]
    if task not in tasks:
        raise ValueError(f"Unknown task {task}")
    choices = [
        (t, int(d["seed"])) for t in (TASKS if batch else [task]) for d in tasks[t]
    ]
    if batch:
        if seed is not None:
            raise ValueError("Use either --batch or --seed")
        return choices
    target = choices[0] if seed is None else (task, seed)
    if target not in choices:
        raise ValueError(f"Invalid scene {target}, valid pairs: {choices}")
    return [target]


def _lines(path: Path):
    if path.exists():
        with path.open(encoding="utf8") as stream:
            for row in stream:
                if row.strip():
                    yield json.loads(row)


def index(root: Path, db: Path) -> dict:
    """Index action provenance and native verdicts, retaining unknowns."""
    files = sorted(root.rglob("task.json"))
    if not files:
        raise FileNotFoundError(f"No task.json under {root}")
    con = sqlite3.connect(db)
    try:
        with con:
            con.execute("""CREATE TABLE IF NOT EXISTS episodes(
                path TEXT PRIMARY KEY,task_id TEXT,instruction TEXT,environment_success INTEGER,
                n_predictions INTEGER,n_actions INTEGER,n_vla INTEGER,n_tool INTEGER,
                n_direct INTEGER,n_other INTEGER)""")
            for p in files:
                doc = json.loads(p.read_text())
                task = doc.get("task") or doc
                result = task.get("result") or doc.get("result") or {}
                val = (result.get("data") or {}).get("environment_success")
                verdict = int(val) if type(val) is bool else None
                cnt = Counter(
                    a.get("source") for a in _lines(p.parent / "actions.jsonl")
                )
                n = sum(cnt.values())
                nv, nt, nd = cnt["vla"], cnt["tool_computed"], cnt["direct"]
                npred = sum(1 for _ in _lines(p.parent / "predictions.jsonl"))
                row = (
                    str(p.resolve()),
                    task.get("task_id", p.parent.name),
                    task.get("instruction"),
                    verdict,
                    npred,
                    n,
                    nv,
                    nt,
                    nd,
                    n - nv - nt - nd,
                )
                con.execute(
                    "INSERT OR REPLACE INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?)", row
                )
        return {
            str(v): {"episodes": n, "used_vla": nv}
            for v, n, nv in con.execute(
                "SELECT environment_success,count(*),sum(n_vla>0) FROM episodes GROUP BY 1"
            )
        }
    finally:
        con.close()


def main() -> None:
    """Launch setup, planner checks, a dry run, real episodes or indexing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["setup", "check", "dry", "run", "index"])
    parser.add_argument("--task", default=TASKS[0])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument(
        "--memory", type=Path, help="Local corpus instead of public HF memory"
    )
    parser.add_argument("--root", type=Path, default=RUNS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "setup":
        _setup()
        return
    if args.mode == "index":
        print(json.dumps(index(root, root / "episodes.sqlite"), indent=2))
        for manifest in root.glob("*.run.json"):
            if not list(
                (root / manifest.name.removesuffix(".run.json")).rglob("task.json")
            ):
                print("Missing trajectory:", manifest.name, file=sys.stderr)
        return
    model = os.getenv("MODEL", "openai:gpt-5.5")
    planner = ["--planner", os.getenv("PLANNER", "api"), "--model", model]
    if args.mode == "check":
        _run("rpent-check-llm", *planner)
        return
    memory = ["--memory-profile", "hf"]
    if args.memory:
        if not args.memory.is_dir():
            parser.error("--memory must be an existing directory")
        memory = [
            "--memory-profile",
            "local",
            "--memory-dir",
            str(args.memory.resolve()),
        ]
    elif os.getenv("MEM_REV"):
        memory.extend(["--memory-repo", "RLinf/RPent-memory@" + os.environ["MEM_REV"]])
    for task, seed in select(args.task, args.seed, args.batch):
        output = root / f"{task}_{seed}_{uuid.uuid4().hex[:12]}"
        command = [
            "rpent",
            "--robot",
            "robotwin",
            "--task-name",
            task,
            "--task-config",
            "demo_randomized",
            "--seed",
            str(seed),
            *planner,
            *memory,
            "--env-cuda-device",
            os.getenv("SIM_GPU", "0"),
            "--am-cuda-device",
            os.getenv("VLA_GPU", "1"),
            "--record-trajectory",
            "--output-dir",
            str(output),
        ]
        print(shlex.join(command), flush=True)
        if args.mode == "run":
            root.mkdir(parents=True, exist_ok=True)
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip()
            output.with_suffix(".run.json").write_text(
                json.dumps(
                    {
                        "commit": commit,
                        "command": command,
                        "model_path": _env()["LINGBOT_MODEL_PATH"],
                        "setup_model_revision": REV,
                    },
                    indent=2,
                )
            )
            _run(*command)


if __name__ == "__main__":
    main()
