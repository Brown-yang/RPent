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

"""Task graphs, observed skill transitions and conservative plan selection."""

import argparse
import json
import math
import sqlite3
from pathlib import Path

from taskgraph.handover import paired

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY,kind TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS edges(src TEXT REFERENCES nodes(id),rel TEXT,dst TEXT REFERENCES nodes(id),
scope TEXT NOT NULL,PRIMARY KEY(src,rel,dst,scope));
CREATE TABLE IF NOT EXISTS trials(seed INTEGER,init_hash TEXT,donor TEXT,receiver TEXT,split TEXT,
grasp INTEGER,handoff INTEGER,goal INTEGER,evidence TEXT,PRIMARY KEY(seed,donor,receiver));
CREATE VIEW IF NOT EXISTS compatibility AS
SELECT donor, receiver, count(*) AS attempts, sum(grasp) AS grasps, sum(handoff) AS handoffs,
(sum(handoff)+1.0)/(sum(grasp)+2) AS p_pass_given_grasp,
(sum(goal)+1.0)/(count(*)+2) AS p_goal
FROM trials WHERE split='train' GROUP BY donor,receiver;
"""
ROUTES = {
    "sorting": ["grasp", "place"],
    "transfer": ["grasp", "handoff", "place"],
    "held_fit": ["align", "insert"],
}


def initialize(db: sqlite3.Connection) -> None:
    """Initialize reusable skills with task-specific ordering constraints."""
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    with db:
        for task, skills in ROUTES.items():
            db.execute("INSERT OR IGNORE INTO nodes VALUES (?, 'task')", (task,))
            for skill in skills:
                db.execute("INSERT OR IGNORE INTO nodes VALUES (?, 'skill')", (skill,))
                db.execute(
                    "INSERT OR IGNORE INTO edges VALUES (?, 'contains', ?, ?)",
                    (task, skill, task),
                )
            for a, b in zip(skills, skills[1:]):
                db.execute(
                    "INSERT OR IGNORE INTO edges VALUES (?, 'before', ?, ?)",
                    (a, b, task),
                )
        for skill, relation, condition in [
            ("handoff", "requires", "receiver_clear"),
            ("handoff", "produces", "held"),
            ("align", "requires", "held"),
            ("align", "produces", "aligned"),
            ("insert", "requires", "aligned"),
            ("insert", "produces", "seated"),
        ]:
            db.execute(
                "INSERT OR IGNORE INTO nodes VALUES (?, 'predicate')", (condition,)
            )
            db.execute(
                "INSERT OR IGNORE INTO edges VALUES (?,?,?,'shared')",
                (skill, relation, condition),
            )


def ingest(db: sqlite3.Connection, rows: list[dict], split: str) -> None:
    """Import only complete paired trials without crossing split boundaries."""
    if split not in {"pilot", "train", "val", "test"}:
        raise ValueError("Unknown split")
    paired(rows)
    with db:
        for r in rows:
            for other, initial, assigned in db.execute(
                "SELECT seed,init_hash,split FROM trials WHERE seed=? OR init_hash=?",
                (r["seed"], r["init_hash"]),
            ):
                if (other, initial, assigned) != (r["seed"], r["init_hash"], split):
                    raise ValueError("Scene reused or split conflict")
            db.execute(
                "INSERT INTO trials VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    r["seed"],
                    r["init_hash"],
                    r["donor"],
                    r["receiver"],
                    split,
                    r["grasp"],
                    r["handoff"],
                    r["goal"],
                    json.dumps(r, sort_keys=True),
                ),
            )


def compose(db: sqlite3.Connection, start: str, goal: str) -> list[str]:
    """Find a shortest skill chain using recorded order and matching predicates."""
    path = db.execute(
        """
    WITH RECURSIVE links(src,dst) AS (
      SELECT src,dst FROM edges WHERE rel='before'
      UNION SELECT a.src,b.src FROM edges a JOIN edges b ON a.dst=b.dst
      WHERE a.rel='produces' AND b.rel='requires'
    ), paths(step,visited,depth) AS (
      SELECT id,'|'||id||'|',0 FROM nodes WHERE kind='skill' AND id=?
      UNION ALL
      SELECT l.dst,p.visited||l.dst||'|',p.depth+1 FROM paths p JOIN links l ON p.step=l.src
      WHERE instr(p.visited,'|'||l.dst||'|')=0
    )
    SELECT visited FROM paths WHERE step=? ORDER BY depth,visited LIMIT 1""",
        (start, goal),
    ).fetchone()
    return path[0].strip("|").split("|") if path else []


def recommend(db: sqlite3.Connection, receiver: str, minimum: int = 5) -> dict:
    """Rank donor bands by joint grasp and handoff success for a fixed receiver."""
    if receiver not in {"low", "high"} or minimum < 1:
        raise ValueError("Expected low or high and a positive minimum")
    paths = db.execute("""SELECT DISTINCT e.scope FROM edges e
       WHERE e.src='grasp' AND e.rel='before' AND e.dst='handoff' ORDER BY e.scope""").fetchall()
    if not paths:
        return {"donor": None, "reason": "missing transition"}
    scores = {}
    for donor, n, g, h, conditional in db.execute(
        "SELECT donor,attempts,grasps,handoffs,p_pass_given_grasp FROM compatibility WHERE receiver=?",
        (receiver,),
    ):
        scores[donor] = {
            "attempts": n,
            "grasps": g,
            "p_pass_given_grasp": conditional,
            "p_joint": (h + 1) / (n + 2),
        }
    answer = {"sources": [p[0] for p in paths], "scores": scores, "donor": None}
    if len(scores) != 2 or min(v["attempts"] for v in scores.values()) < minimum:
        return dict(answer, reason="insufficient support")
    if scores["low"]["p_joint"] == scores["high"]["p_joint"]:
        return dict(answer, reason="tie")
    answer["donor"] = max(scores, key=lambda k: scores[k]["p_joint"])
    return answer


def choose(plans: list[dict], weight: float) -> dict:
    """Compare externally estimated full-task probabilities on feasible plans."""
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Invalid cost weight")
    best = {}
    for p in plans:
        group = p["kind"]
        if group not in {"solo", "team"} or type(p["feasible"]) is not bool:
            raise ValueError("Expected solo or team and a boolean feasibility flag")
        if not p["feasible"]:
            continue
        if not 0 <= p["success"] <= 1 or not 0 <= p["cost"] <= 1:
            raise ValueError("Success and cost must be normalized")
        score = p["success"] - weight * p["cost"]
        if group not in best or score > best[group][0]:
            best[group] = (score, p["name"])
    if not best:
        return {"plan": None, "reason": "replan"}
    delta = best["team"][0] - best["solo"][0] if len(best) == 2 else None
    kind = max(best, key=lambda k: (best[k][0], k == "solo"))
    return {
        "plan": best[kind][1],
        "kind": kind,
        "utility": best[kind][0],
        "delta": delta,
    }


def main() -> None:
    """Import stage events, inspect graph edges or compare candidate plans."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "query", "plan"])
    parser.add_argument(
        "--db", type=Path, default=Path("logs/taskgraph/knowledge.sqlite")
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--split", choices=["pilot", "train", "val", "test"], default="pilot"
    )
    parser.add_argument("--receiver", choices=["low", "high"], default="high")
    parser.add_argument("--weight", type=float, default=0.1)
    args = parser.parse_args()
    if args.mode == "plan":
        if not args.input:
            parser.error("Expected --input plans.json")
        print(
            json.dumps(
                choose(json.loads(args.input.read_text()), args.weight), indent=2
            )
        )
        return
    args.db.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(args.db)
    try:
        initialize(db)
        if args.mode == "build" and args.input:
            rows = [
                json.loads(p.read_text()) for p in sorted(args.input.glob("*_*_*.json"))
            ]
            ingest(db, rows, args.split)
        print(
            json.dumps(
                {
                    "candidate": compose(db, "grasp", "insert"),
                    "handoff": recommend(db, args.receiver),
                },
                indent=2,
            )
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
