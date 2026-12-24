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

"""A typed task graph with evidence links and backward chaining over skill effects."""

import csv
import json
import sqlite3
from pathlib import Path

from taskgraph.handover import paired
from taskgraph.online import TRIALS

BLOCK = "handover_block"
MIC = "handover_mic"
STACK = "stack_blocks_two"
INSERT = "insert_block"
PILOT = (BLOCK, MIC, STACK)
OBJECTS = {BLOCK: "block", INSERT: "block", MIC: "microphone", STACK: "cubes"}
BANDS = {
    "block": ("low", "middle", "high"),
    "microphone": ("zone_a", "zone_b"),
    "cubes": (),
}
RECEIVERS = {"block": ("low", "high"), "microphone": ("zone_a", "zone_b"), "cubes": ()}
# Each triple is a skill, its input state and its observable effect.
TRANSFER = (
    ("grasp", "visible", "donor_holds"),
    ("handoff", "donor_holds", "receiver_holds"),
)
SKILLS = {
    BLOCK: (*TRANSFER, ("place", "receiver_holds", "on_pad")),
    MIC: TRANSFER,
    INSERT: (
        *TRANSFER,
        ("align", "receiver_holds", "aligned"),
        ("insert", "aligned", "seated"),
    ),
    STACK: (
        ("place_base", "visible", "base_ready"),
        ("stack", "base_ready", "stacked"),
    ),
}
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE nodes(id TEXT PRIMARY KEY, kind TEXT NOT NULL);
CREATE TABLE edges(src TEXT REFERENCES nodes, rel TEXT NOT NULL, dst TEXT REFERENCES nodes,
                   PRIMARY KEY(src,rel,dst));
CREATE INDEX reverse_edge ON edges(dst,rel);
CREATE TABLE trials(
 id TEXT PRIMARY KEY REFERENCES nodes, task TEXT, seed INTEGER, initial TEXT NOT NULL,
 donor TEXT, receiver TEXT, source TEXT, grasp INTEGER, handoff INTEGER, goal INTEGER, matched INTEGER,
 failure TEXT, frames INTEGER, version TEXT, provenance TEXT, split TEXT CHECK(split='train') NOT NULL
);
CREATE INDEX by_request ON trials(task,receiver,donor);
CREATE TABLE events(trial TEXT REFERENCES trials, frame INTEGER, action INTEGER, stage TEXT,
                     object_pose TEXT, contacts TEXT, PRIMARY KEY(trial,frame));
"""


def initialize(db: sqlite3.Connection) -> None:
    """Create the task ontology. Skill instances are scoped to a single task."""
    db.executescript(SCHEMA)
    for name, skills in SKILLS.items():
        obj = OBJECTS[name]

        def node(kind, value):
            key = f"{kind}:{value}"
            db.execute("INSERT OR IGNORE INTO nodes VALUES(?,?)", (key, kind))
            return key

        def link(a, rel, b):
            db.execute("INSERT OR IGNORE INTO edges VALUES(?,?,?)", (a, rel, b))

        task = node("task", name)
        thing = node("object", obj)
        link(task, "acts_on", thing)
        for band in BANDS[obj]:
            link(thing, "has_region", node("region", f"{obj}/{band}"))
        link(task, "goal", node("state", f"{name}/{skills[-1][2]}"))
        for step, before, after in skills:
            s = node("skill", f"{name}/{step}")
            link(task, "contains", s)
            link(s, "requires", node("state", f"{name}/{before}"))
            link(s, "produces", node("state", f"{name}/{after}"))
            role = {
                "grasp": "donor",
                "handoff": "both",
                "stack": "stacker",
                "place_base": "base",
            }.get(step, "receiver")
            link(s, "performed_by", node("role", role))
            if step == "handoff":
                link(s, "reserve_for_receiver", node("variable", "receiver"))
                link(s, "uses_evidence", node("task", MIC if name == MIC else BLOCK))
            if step == "insert":
                link(s, "receiver_must_leave_free", node("region", "block/low"))
    db.commit()


def add_trial(
    db: sqlite3.Connection, row: dict, provenance: dict, frames: list[dict]
) -> None:
    """Link an independently assigned training trial to both requested regions."""
    task = row["task"]
    obj = OBJECTS[task]
    historical = row["source"] == "native_script"
    seeds = range(220000, 220006) if historical else range(250000, 251000)
    if (
        row["split"] != "train"
        or row["seed"] not in seeds
        or row["source"] not in ("native_script", "lingbot")
        or any(type(row[k]) is not bool for k in ("grasp", "handoff", "goal"))
        or (row["handoff"] and not row["grasp"])
        or not row["initial"]
        or task not in ((BLOCK,) if historical else (BLOCK, MIC))
        or row["donor"] not in BANDS[obj]
        or row["receiver"] not in RECEIVERS[obj]
    ):
        raise ValueError(f"Unapproved training record {row['id']}")
    if db.execute(
        "SELECT 1 FROM trials WHERE initial=? AND (task<>? OR seed<>?)",
        (row["initial"], task, row["seed"]),
    ).fetchone():
        raise ValueError("A training reset was assigned to different scenes")
    if not historical and (
        not frames
        or len(frames) != row["frames"]
        or any(f["frame"] != i or len(f["pose"]) != 7 for i, f in enumerate(frames))
    ):
        raise ValueError("Expected one indexed pose per training video frame")
    match = (
        None
        if historical
        else (
            provenance["measured"] == row["donor"]
            and provenance["held"] == row["donor"]
            and provenance["received"] == row["receiver"]
        )
    )
    key = f"trial:{row['id']}"
    db.execute("INSERT INTO nodes VALUES(?, 'trial')", (key,))
    db.execute(
        """INSERT INTO trials VALUES(:key,:task,:seed,:initial,:donor,:receiver,
        :source,:grasp,:handoff,:goal,:matched,:failure,:frames,:version,:provenance,'train')""",
        {
            **row,
            "matched": match,
            "key": key,
            "provenance": json.dumps(provenance, allow_nan=False),
        },
    )
    db.executemany(
        "INSERT INTO edges VALUES(?,?,?)",
        [
            (f"task:{task}", "observed", key),
            (key, "commanded", f"region:{obj}/{row['donor']}"),
            (key, "requested", f"region:{obj}/{row['receiver']}"),
            (
                key,
                "achieved" if row["handoff"] else "missed",
                f"state:{task}/receiver_holds",
            ),
        ],
    )
    for column in ("measured", "held", "received"):
        value = provenance.get(column)
        if value in BANDS[obj]:
            db.execute(
                "INSERT INTO edges VALUES(?,?,?)",
                (key, column, f"region:{obj}/{value}"),
            )
    db.executemany(
        "INSERT INTO events VALUES(?,?,?,?,?,?)",
        [
            (
                key,
                f["frame"],
                f["action"],
                f["stage"],
                json.dumps(f["pose"], allow_nan=False),
                json.dumps(f["contacts"], allow_nan=False),
            )
            for f in frames
        ],
    )


def load_release(db: sqlite3.Connection) -> None:
    """Ingest the 24 release training records without inventing missing frame poses."""
    rows = []
    with TRIALS.open(newline="") as stream:
        for line, r in enumerate(csv.DictReader(stream), 2):
            if r["split"] != "train":
                continue
            rows.append(
                {
                    **r,
                    "seed": int(r["seed"]),
                    "frames": int(r["frames"]),
                    "line": line,
                    **{
                        k: {"False": False, "True": True}[r[k]]
                        for k in ("grasp", "handoff", "goal")
                    },
                }
            )
    paired(rows)
    if len(rows) != 24 or {r["seed"] for r in rows} != set(range(220000, 220006)):
        raise ValueError("Incomplete frozen training set")
    with db:
        for r in rows:
            failure = next((s for s in ("grasp", "handoff", "goal") if not r[s]), None)
            add_trial(
                db,
                {
                    **r,
                    "id": "release_{seed}_{donor}_{receiver}".format(**r),
                    "task": BLOCK,
                    "source": "native_script",
                    "failure": failure,
                    "initial": r["init_hash"],
                    "version": r["asset_revision"],
                },
                {
                    "file": "taskgraph/results/scripted.csv",
                    "line": r["line"],
                    "frame_range": [0, r["frames"] - 1],
                    "coverage": "summary_only",
                },
                [],
            )


def export(db: sqlite3.Connection, path: Path) -> dict:
    """Export a portable edge list and counts without video or credentials."""
    nodes = [
        {"id": i, "kind": k} for i, k in db.execute("SELECT * FROM nodes ORDER BY id")
    ]
    edges = [
        {"source": s, "relation": r, "target": d}
        for s, r, d in db.execute("SELECT * FROM edges ORDER BY src,rel,dst")
    ]
    stats = {
        "nodes": len(nodes),
        "edges": len(edges),
        "trials": db.execute("SELECT count(*) FROM trials").fetchone()[0],
        "frames": db.execute("SELECT count(*) FROM events").fetchone()[0],
    }
    path.write_text(
        json.dumps({"stats": stats, "nodes": nodes, "edges": edges}, indent=2) + "\n"
    )
    return stats


def _targets(db, src, rel):
    return [
        v
        for (v,) in db.execute(
            "SELECT dst FROM edges WHERE src=? AND rel=? ORDER BY dst", (src, rel)
        )
    ]


def _plan(db, task):
    """Follow actual goal, effect and precondition edges, collecting constraints en route."""
    steps = []
    roles = {}
    path = []
    rules = {}
    state = _targets(db, f"task:{task}", "goal")
    if len(state) != 1:
        return None
    goal = state[0]
    path.append([f"task:{task}", "goal", goal])
    while goal != f"state:{task}/visible":
        producers = [
            s
            for (s,) in db.execute(
                """SELECT e.src FROM edges e JOIN edges t ON t.dst=e.src
              WHERE e.rel='produces' AND e.dst=? AND t.src=? AND t.rel='contains'""",
                (goal, f"task:{task}"),
            )
        ]
        if len(producers) != 1 or producers[0] in steps:
            return None
        skill = producers[0]
        steps.append(skill)
        owners = _targets(db, skill, "performed_by")
        if len(owners) != 1:
            return None
        roles[skill.split("/")[-1]] = owners[0].split(":")[-1]
        inputs = _targets(db, skill, "requires")
        if len(inputs) != 1:
            return None
        path.extend([[goal, "produced_by", skill], [skill, "requires", inputs[0]]])
        for rel in (
            "reserve_for_receiver",
            "receiver_must_leave_free",
            "uses_evidence",
            "performed_by",
        ):
            for dst in _targets(db, skill, rel):
                path.append([skill, rel, dst])
                rules.setdefault(rel, []).append(dst)
        goal = inputs[0]
    return {
        "steps": [s.split("/")[-1] for s in reversed(steps)],
        "roles": roles,
        "path": path,
        "rules": rules,
    }


def _support(db, task, receiver, donor, graph, minimum):
    if graph:
        # Follow skill -> evidence task -> trial -> requested and commanded regions.
        sql = """SELECT t.id,t.seed,t.handoff,t.goal,t.source,t.matched FROM edges e JOIN trials t ON e.dst=t.id
               JOIN edges a ON a.src=t.id AND a.rel='commanded'
               JOIN edges b ON b.src=t.id AND b.rel='requested'
               WHERE e.src=? AND e.rel='observed' AND a.dst=? AND b.dst=? ORDER BY t.id"""
        args = (
            f"task:{task}",
            f"region:{OBJECTS[task]}/{donor}",
            f"region:{OBJECTS[task]}/{receiver}",
        )
    else:
        sql = """SELECT id,seed,handoff,goal,source,matched FROM trials
               WHERE task=? AND donor=? AND receiver=? ORDER BY id"""
        args = (task, donor, receiver)
    all_rows = db.execute(sql, args).fetchall()
    live = [r for r in all_rows if r[4] == "lingbot"]
    prior = [r for r in all_rows if r[4] == "native_script"]
    # Prefer matched VLA evidence, keeping the historical script prior separate.
    rows = live if len({r[1] for r in live}) >= minimum or not prior else prior
    hits = sum(bool(x[2]) and x[5] != 0 for x in rows)
    return {
        "source_counts": {"lingbot": len(live), "native_script": len(prior)},
        "support": len({x[1] for x in rows}),
        "attempts": len(rows),
        "successes": hits,
        "goals": sum(x[3] for x in rows),
        "score": (1 + hits) / (len(rows) + 2),
        "evidence": [x[0] for x in rows],
        "sources": sorted({x[4] for x in rows}),
    }


def query(
    db: sqlite3.Connection,
    task: str,
    receiver: str | None,
    *,
    method: str = "graph",
    blocked: dict[str, str] | None = None,
    minimum: int = 3,
    allow_rebind: bool = False,
) -> dict:
    """Compare matched graph, flat and geometric choices with explicit abstentions."""
    if (
        task not in OBJECTS
        or method not in ("native", "flat", "geometry", "graph")
        or minimum < 1
    ):
        raise ValueError("Invalid task, decision method or minimum support")
    obj = OBJECTS[task]
    if receiver is not None and receiver not in RECEIVERS[obj]:
        raise ValueError(f"Unknown receiving region for {obj}: {receiver}")
    result = {
        "task": task,
        "method": method,
        "receiver": receiver,
        "donor": None,
        "candidates": {},
        "path": [],
        "steps": [],
        "reason": None,
        "minimum": minimum,
    }
    if method == "native":
        return {**result, "reason": "native_instruction"}
    plan = _plan(db, task) if method == "graph" else None
    if method == "graph" and plan is None:
        return {**result, "reason": "missing_dependency"}
    if plan:
        result.update(plan)
    if task == STACK:
        return {**result, "reason": "no_handover"}
    evidence_task = BLOCK if task == INSERT else task
    reserve = method == "geometry"
    if plan:
        rules = plan["rules"]
        if (
            len(rules.get("uses_evidence", [])) != 1
            or "reserve_for_receiver" not in rules
        ):
            return {**result, "reason": "missing_handoff_rule"}
        evidence_task = rules["uses_evidence"][0].split(":")[1]
        free = [v.split("/")[-1] for v in rules.get("receiver_must_leave_free", [])]
        result["free"] = free
        reserve = True
    else:
        free = ["low"] if method == "geometry" and task == INSERT else []
    if receiver in free and not allow_rebind:
        return {**result, "reason": "insertion_end_occupied"}
    if receiver is None or receiver in free:
        feasible = [b for b in RECEIVERS[obj] if b not in free]
        if len(feasible) != 1:
            return {**result, "reason": "receiver_required"}
        result["derived_from"] = receiver
        result["receiver"] = receiver = feasible[0]
    if plan:
        result["path"].append(
            ["variable:receiver", "bound_to", f"region:{obj}/{receiver}"]
        )
    candidates = list(BANDS[obj])
    if plan:
        regions = _targets(db, "object:" + obj, "has_region")
        candidates = [c for c in candidates if f"region:{obj}/{c}" in regions]
    best = []
    for d in candidates:
        rejection = (blocked or {}).get(d)
        if reserve and receiver == d:
            rejection = "receiver_conflict"
        if method == "geometry":
            stats = {"score": abs(candidates.index(d) - candidates.index(receiver))}
        else:
            stats = _support(db, evidence_task, receiver, d, method == "graph", minimum)
            if stats["support"] < minimum:
                rejection = rejection or "insufficient_support"
            elif not stats["successes"]:
                rejection = rejection or "no_success"
        result["candidates"][d] = {**stats, "rejection": rejection}
        if rejection is None:
            best.append((stats["score"], d))
    best.sort(reverse=True)
    if not best:
        result["reason"] = "no_supported_feasible_grasp"
    elif len(best) > 1 and best[0][0] == best[1][0]:
        result["reason"] = "tie"
    else:
        result["donor"] = best[0][1]
    return result
