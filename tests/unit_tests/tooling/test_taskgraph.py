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

"""CPU-only contracts. Synthetic labels are not robot outcomes."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from taskgraph import handover, knowledge, run


def _rows(start: int, n: int) -> list[dict]:
    rows = handover.design(start, n)
    for row in rows:
        ok = row["donor"] != row["receiver"]
        row.update(
            init_hash=str(row["seed"]),
            asset_revision="fixture",
            grasp=True,
            handoff=ok,
            goal=ok,
        )
    return rows


class TestTaskGraph(unittest.TestCase):
    def test_official(self) -> None:
        self.assertEqual(
            run.select("handover_block", None), [("handover_block", 100001)]
        )
        self.assertEqual(len(set(run.select("handover_block", None, True))), 15)
        with self.assertRaises(ValueError):
            run.select("handover_block", 100000)

    def test_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, v in enumerate((True, False, None)):
                d = root / str(i)
                d.mkdir()
                record = {"result": {"data": {"environment_success": v}}}
                (d / "task.json").write_text(
                    json.dumps({"task": record} if i else record)
                )
                (d / "actions.jsonl").write_text(
                    '{"source":"vla"}\n{"source":"direct"}\n' if i else ""
                )
            stats = run.index(root, root / "db")
            self.assertEqual(stats, run.index(root, root / "db"))
            self.assertEqual(set(stats), {"0", "1", "None"})
            self.assertEqual(stats["1"], {"episodes": 1, "used_vla": 0})

    def test_design(self) -> None:
        rows = _rows(0, 40)
        self.assertEqual(len(rows), 160)
        summary = handover.paired(rows)
        self.assertEqual(summary["goal"]["opposite_minus_same"], 1)
        self.assertEqual(summary["grasp"]["opposite_minus_same"], 0)

    def test_invalid_pair(self) -> None:
        for key, value in (
            ("init_hash", "wrong"),
            ("grasp", 1),
            ("asset_revision", "mixed"),
        ):
            rows = _rows(0, 1)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                handover.paired(rows)
        with self.assertRaises(ValueError):
            handover.paired(_rows(0, 1)[:-1])

    def test_train_only(self) -> None:
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        knowledge.initialize(db)
        self.assertEqual(
            knowledge.compose(db, "grasp", "insert"),
            ["grasp", "handoff", "align", "insert"],
        )
        self.assertEqual(knowledge.compose(db, "insert", "grasp"), [])
        knowledge.ingest(db, _rows(0, 5), "test")
        self.assertIsNone(knowledge.recommend(db, "low")["donor"])
        with self.assertRaises(ValueError):
            knowledge.ingest(db, _rows(0, 5), "train")
        knowledge.ingest(db, _rows(10, 5), "train")
        self.assertEqual(knowledge.recommend(db, "high")["donor"], "low")
        self.assertEqual(knowledge.recommend(db, "low")["donor"], "high")
        db.execute("DELETE FROM edges WHERE rel='before'")
        self.assertIsNone(knowledge.recommend(db, "high")["donor"])

    def test_roles(self) -> None:
        a = {
            "kind": "solo",
            "success": 0.75,
            "cost": 0.2,
            "name": "A",
            "feasible": True,
        }
        b = dict(a, kind="team", name="AB")
        self.assertEqual(knowledge.choose([b, a], 0.1)["plan"], "A")
        self.assertIsNone(knowledge.choose([b], 0.1)["delta"])
        self.assertIsNone(knowledge.choose([], 0.1)["plan"])
        self.assertEqual(knowledge.choose([a, dict(b, success=0.9)], 0.1)["plan"], "AB")
        self.assertEqual(
            knowledge.choose([a, dict(b, success=0.99, feasible=False)], 0.1)["plan"],
            "A",
        )
        with self.assertRaises(ValueError):
            knowledge.choose([dict(a, success=1.5)], 0.1)
