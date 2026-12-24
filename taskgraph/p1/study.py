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

"""Specify matched policies, audit saved rollouts and import independent training data."""

import hashlib
import itertools
import json
import random
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from taskgraph.p0.protocol import save_json, write_csv
from taskgraph.p1 import graph
from taskgraph.p1.graph import (
    BANDS,
    BLOCK,
    INSERT,
    MIC,
    OBJECTS,
    PILOT,
    RECEIVERS,
    STACK,
)
from taskgraph.run import SUITE

METHODS = ("native", "geometry", "flat", "graph")


def digest(path: Path) -> str:
    """Hash evidence incrementally, including recorded videos."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def design(kind: str, scenes: int, mode: str = "external") -> list[dict]:
    """Keep the additional training resets disjoint from development and pilot scenes."""
    if kind not in ("train", "smoke", "pilot", "assembly") or mode not in (
        "external",
        "predicted",
    ):
        raise ValueError("Invalid study or receiver policy")
    if not 1 <= scenes <= (100 if kind == "train" else 5) or (
        kind == "smoke" and scenes != 1
    ):
        raise ValueError(
            "Use one smoke scene, 1-5 official scenes or 1-100 training scenes"
        )
    if kind == "train" and mode != "external":
        raise ValueError("Training requires assigned receiver regions")
    tasks = {
        "train": (BLOCK, MIC),
        "smoke": (BLOCK,),
        "assembly": (INSERT,),
        "pilot": PILOT,
    }[kind]
    official = json.loads(SUITE.read_text())["tasks"]
    rows = []
    for i, task in itertools.product(range(scenes), tasks):
        obj = OBJECTS[task]
        if kind == "train":
            seed = (250000 if task == BLOCK else 250500) + i
            cases = [
                ("forced", d, r)
                for d, r in itertools.product(BANDS[obj], RECEIVERS[obj])
            ]
        else:
            seed = official[BLOCK if task == INSERT else task][i]["seed"]
            methods = ("native", "graph") if kind == "smoke" else METHODS
            target = (
                None
                if task == STACK or mode == "predicted"
                else (
                    "high"
                    if task == INSERT
                    else RECEIVERS[obj][(i + int(task == MIC)) % 2]
                )
            )
            cases = [(method, None, target) for method in methods]
        random.Random(f"p1-v1:{task}:{seed}").shuffle(cases)
        for order, (method, d, r) in enumerate(cases):
            rows.append(
                {
                    "id": f"{task}_{seed}_{method}" + (f"_{d}_{r}" if d else ""),
                    "task": task,
                    "seed": int(seed),
                    "split": "train" if kind == "train" else "pilot",
                    "method": method,
                    "receiver": r,
                    "donor": d,
                    "order": order,
                    "angle": 45 if task == INSERT else 0,
                }
            )
    return rows


def _read(path):
    return json.loads(path.read_text())


def _stream(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def evidence_hashes(path: Path) -> dict:
    """Bind trial summaries to immutable input, output, decision and frame files."""
    return {
        name: digest(path / name)
        for name in (
            "reset.json",
            "events.jsonl",
            "decisions.jsonl",
            "queries.jsonl",
            "rollout.mp4",
        )
    }


def read_study(root: Path, training: bool = False) -> tuple[dict, list]:
    """Require an exact complete plan and matched scenes before import or scoring."""
    manifest = _read(root / "manifest.json")
    if training and manifest.get("kind") != "train":
        raise ValueError("Only independent training collections can enter the graph")
    rows = design(manifest["kind"], manifest["scenes"], manifest["mode"])
    if rows != manifest["rows"]:
        raise ValueError("Saved plan differs from frozen study")
    results = []
    pairs = defaultdict(set)
    for spec in rows:
        path = root / spec["id"]
        row = _read(path / "trial.json")
        if (
            row["spec"] != {**spec, **manifest["settings"]}
            or row["run"] != manifest["run"]
        ):
            raise ValueError(f"Mismatched plan or budget at {path}")
        if (
            type(row["goal"]) is not bool
            or not row["initial"]
            or not row["asset_revision"]
        ):
            raise ValueError(f"Invalid trial outcome at {path}")
        if row["stop"] == "timeout":
            if training or row["goal"] or row["native"] is not None:
                raise ValueError(
                    f"Cannot use an incomplete trial as training data: {path}"
                )
        else:
            if row["files"] != evidence_hashes(path):
                raise ValueError(f"Evidence hash mismatch at {path}")
            if (
                row["frames"] != row["actions"] + 1
                or not row["vla_calls"]
                or type(row["native"]) is not bool
                or (row["goal"] != row["native"] and spec["task"] != INSERT)
                or (row["goal"] and not row["native"])
            ):
                raise ValueError(f"Invalid native or VLA record at {path}")
            first = next(_stream(path / "queries.jsonl"))
            if first["action"] != 0:
                raise ValueError(f"Expected query before the first action at {path}")
            calls = [
                d
                for d in _stream(path / "decisions.jsonl")
                if d["event"] == "call_lingbot"
            ]
            if (
                len(calls) != row["vla_calls"]
                or calls[0]["action"] != 0
                or first["plan"]["donor"] != row["recommended"]
                or calls[0]["donor"] != row["recommended"]
                or (calls[0]["instruction"] != row["instruction"])
                != (row["recommended"] is not None)
            ):
                raise ValueError(
                    f"Query and first LingBot instruction disagree at {path}"
                )
            row["guided_calls"] = sum(
                c["instruction"] != row["instruction"] for c in calls
            )
        pairs[spec["task"], spec["seed"]].add(
            (
                row["initial"],
                row["instruction"],
                row["asset_revision"],
                row["donor_arm"],
            )
        )
        results.append(row)
    if (
        any(len(v) != 1 for v in pairs.values())
        or len({r["asset_revision"] for r in results}) != 1
    ):
        raise ValueError(
            "Reset state, role, instruction or asset revision changed across matched trials"
        )
    return manifest, results


def _ingest(db, root):
    manifest, rows = read_study(root, training=True)
    with db:
        for row in rows:
            spec = row["spec"]
            path = root / spec["id"]
            frames = list(_stream(path / "events.jsonl"))
            if any(
                f["action"] != i or (i and f["source"] not in ("vla", "vla_axis"))
                for i, f in enumerate(frames)
            ):
                raise ValueError("Unexpected action source or index")
            if (
                spec["method"] != "forced"
                or row["recommended"] != spec["donor"]
                or row["receiver_request"]["receiver"] != spec["receiver"]
            ):
                raise ValueError("Mismatched training assignment")
            graph.add_trial(
                db,
                {
                    **spec,
                    "source": "lingbot",
                    "initial": row["initial"],
                    "frames": row["frames"],
                    "version": manifest["run"],
                    "failure": (row["first_failure"] or {}).get("reason"),
                    "grasp": row["grasp"],
                    "handoff": row["handoff"],
                    "goal": row["goal"],
                },
                {
                    "path": str(path.resolve()),
                    "files": row["files"],
                    "movie": "rollout.mp4",
                    "asset_revision": row["asset_revision"],
                    "measured": row["measured"],
                    "held": row["held"],
                    "received": row["received"],
                    "donor_arm": row["donor_arm"],
                    "coverage": "full",
                },
                frames,
            )


def build(root: Path, training: Path | None = None) -> dict:
    """Publish a fresh snapshot only after validating the complete training collection."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / "knowledge.sqlite"
    if (root / "manifest.json").exists() or (
        target.exists() and not (root / "graph.json").is_file()
    ):
        raise ValueError(
            f"Keep graph builds separate from study or database files at {root}"
        )
    temp = root / "knowledge.building"
    if temp.exists():
        raise ValueError(f"Unfinished graph build at {temp}")
    try:
        with closing(sqlite3.connect(temp)) as db:
            graph.initialize(db)
            graph.load_release(db)
            if training:
                _ingest(db, training)
            stats = graph.export(db, root / "graph.json")
            queries = [
                graph.query(db, t, r)
                for t in (BLOCK, MIC, INSERT, STACK)
                for r in (RECEIVERS[OBJECTS[t]] or (None,))
            ]
            (root / "queries.jsonl").write_text(
                "".join(json.dumps(q) + "\n" for q in queries)
            )
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return {**stats, "database": str(target), "sha256": digest(target)}


def report(root: Path) -> dict:
    """Report within-scene contrasts and costs without mixing custom and official tasks."""
    plan, rows = read_study(root)
    groups = defaultdict(dict)
    episodes = []
    for r in rows:
        spec = r["spec"]
        task, seed, method = spec["task"], spec["seed"], spec["method"]
        failure = r["first_failure"] or {}
        flat = {
            **{
                k: spec[k]
                for k in ("id", "task", "seed", "order", "method", "control", "planner")
            },
            **{
                k: r[k]
                for k in (
                    "initial",
                    "donor_arm",
                    "recommended",
                    "measured",
                    "held",
                    "first_close",
                    "received",
                    "abstention",
                    "bound_receiver",
                    "grasp",
                    "handoff",
                    "native",
                    "goal",
                    "actions",
                    "vla_calls",
                    "adjusted",
                    "query_seconds",
                    "retries",
                    "seconds",
                    "stop",
                )
            },
            "receiver": r["receiver_request"]["receiver"],
            "request_source": r["receiver_request"]["source"],
            "guided_calls": r.get("guided_calls"),
            "failure_stage": failure.get("stage"),
            "failure_reason": failure.get("reason"),
        }
        episodes.append(flat)
        groups[task, seed][method] = flat
    write_csv(root / "episodes.csv", episodes)
    summary = {
        "kind": plan["kind"],
        "trials": len(rows),
        "settings": plan["settings"],
        "timeouts": sum(r["stop"] == "timeout" for r in rows),
        "groups": {},
    }
    for task, method in sorted({(e["task"], e["method"]) for e in episodes}):
        batch = [e for e in episodes if (e["task"], e["method"]) == (task, method)]
        summary["groups"][f"{task}/{method}"] = {
            "n": len(batch),
            "successes": sum(e["goal"] for e in batch),
            "advised": sum(e["recommended"] is not None for e in batch),
            "vla_calls": sum(e["vla_calls"] for e in batch),
            "guided_calls": sum(e["guided_calls"] or 0 for e in batch),
            "abstentions": dict(
                Counter(e["abstention"] for e in batch if e["abstention"])
            ),
            "matched_handoffs": sum(
                bool(e["handoff"])
                and e["recommended"] is not None
                and e["recommended"] == e["measured"] == e["held"]
                and e["bound_receiver"] == e["received"]
                for e in batch
            ),
            "hits": sum(
                e["recommended"] is not None and e["recommended"] == e["measured"]
                for e in batch
            ),
            "seconds": sum(e["seconds"] for e in batch),
            "failures": dict(
                Counter(e["failure_stage"] for e in batch if not e["goal"])
            ),
        }
    if plan["kind"] != "train":
        pairs = []
        for (t, s), arms in groups.items():
            a = arms["graph"]
            for baseline, b in arms.items():
                if baseline == "graph":
                    continue
                if (b["receiver"], b["request_source"]) != (
                    a["receiver"],
                    a["request_source"],
                ):
                    raise ValueError("Receiver mismatch within pair")
                pairs.append(
                    {
                        "task": t,
                        "seed": s,
                        "baseline": baseline,
                        "receiver": a["receiver"],
                        "graph_goal": a["goal"],
                        "baseline_goal": b["goal"],
                        "delta": int(a["goal"]) - int(b["goal"]),
                        "graph_stage": a["failure_stage"],
                        "baseline_stage": b["failure_stage"],
                        "graph_s": a["seconds"],
                        "baseline_s": b["seconds"],
                        "graph_vla": a["vla_calls"],
                        "baseline_vla": b["vla_calls"],
                    }
                )
        write_csv(
            root
            / (
                "assembly_pairs.csv"
                if plan["kind"] == "assembly"
                else "pilot_pairs.csv"
            ),
            pairs,
        )
        summary["contrasts"] = {}
        for t, b in sorted({(p["task"], p["baseline"]) for p in pairs}):
            subset = [p for p in pairs if (p["task"], p["baseline"]) == (t, b)]
            differences = [p["delta"] for p in subset]
            summary["contrasts"][f"{t}/graph-{b}"] = {
                "pairs": len(subset),
                "mean_delta": statistics.mean(differences),
                "wins": differences.count(1),
                "ties": differences.count(0),
                "losses": differences.count(-1),
                "projected_pair_hours_30_scenes": 30
                * statistics.mean(p["graph_s"] + p["baseline_s"] for p in subset)
                / 3600,
            }
    save_json(root / "summary.json", summary)
    return summary
