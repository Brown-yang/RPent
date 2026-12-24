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

"""Reproduce the December block results on CPU from the four released CSVs."""

import csv
import sqlite3
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path

from taskgraph import handover, knowledge

RESULTS = Path(__file__).resolve().parents[3] / "taskgraph" / "results"


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _scripted() -> list[dict]:
    rows = _read("scripted.csv")
    for row in rows:
        row["seed"] = int(row["seed"])
        for stage in ("grasp", "handoff", "goal"):
            row[stage] = {"True": True, "False": False}[row[stage]]
    return rows


class TestTaskGraphRelease(unittest.TestCase):
    """Check the frozen reference tables independently of later experiments."""

    def test_matched_interventions(self) -> None:
        rows = _scripted()
        self.assertEqual(
            Counter(r["split"] for r in rows), {"pilot": 160, "train": 24, "test": 24}
        )
        self.assertEqual(len({r["init_hash"] for r in rows}), 52)
        for split, start, count in (
            ("pilot", 210000, 40),
            ("train", 220000, 6),
            ("test", 230000, 6),
        ):
            batch = [r for r in rows if r["split"] == split]
            self.assertEqual(
                {r["seed"] for r in batch}, set(range(start, start + count))
            )
            with self.subTest(split=split):
                self.assertEqual(handover.paired(batch)["scenes"], count)
        pilot = [r for r in rows if r["split"] == "pilot"]
        for opposite, placements in ((False, 0), (True, 64)):
            group = [r for r in pilot if (r["donor"] != r["receiver"]) == opposite]
            self.assertEqual(sum(r["grasp"] for r in group), 64)
            self.assertEqual(sum(r["goal"] for r in group), placements)

    def test_train_only_recommendations_and_ceiling(self) -> None:
        rows = _scripted()
        train = [r for r in rows if r["split"] == "train"]
        with closing(sqlite3.connect(":memory:")) as db:
            knowledge.initialize(db)
            knowledge.ingest(db, train, "train")
            choices = {t: knowledge.recommend(db, t)["donor"] for t in handover.ZONES}
        self.assertEqual(choices, {"low": "high", "high": "low"})
        test = {
            (r["seed"], r["donor"], r["receiver"]): r["goal"]
            for r in rows
            if r["split"] == "test"
        }
        requests = _read("recommendations.csv")
        self.assertEqual(len(requests), 12)
        self.assertEqual(
            {(int(r["seed"]), r["receiver"]) for r in requests},
            {(s, t) for s, _, t in test},
        )
        for row in requests:
            seed, receiver = int(row["seed"]), row["receiver"]
            donor = choices[receiver]
            self.assertEqual(row["recommended"], donor)
            success = test[seed, donor, receiver]
            self.assertEqual(int(row["recommended_goal"]), success)
            self.assertEqual(int(row["opposite_goal"]), success)
            self.assertEqual(
                max(test[seed, d, receiver] for d in handover.ZONES), success
            )
        self.assertEqual(sum(int(r["recommended_goal"]) for r in requests), 8)

    def test_paired_online_counts(self) -> None:
        runs = [r for r in _read("policies.csv") if r["batch"] == "online"]
        pairs = _read("actions.csv")
        seeds = {str(s) for s in range(100001, 100006)}
        self.assertEqual(len(runs), 10)
        self.assertEqual(len(pairs), 5)
        self.assertEqual({p["seed"] for p in pairs}, seeds)
        for arm in ("base", "graph"):
            episodes = {r["seed"]: r for r in runs if r["arm"] == arm}
            self.assertEqual(set(episodes), seeds)
            for p in pairs:
                seed = p["seed"]
                run = episodes[seed]
                self.assertEqual(run["success"], "1" if seed == "100002" else "0")
                self.assertEqual(p[arm + "_success"], run["success"])
                self.assertEqual(p[arm + "_steps"], run["actions"])
                self.assertEqual(p[arm + "_vla_calls"], run["vla_calls"])
                self.assertLessEqual(int(p["identical_prefix"]), int(run["actions"]))
        self.assertEqual(min(int(p["identical_prefix"]) for p in pairs), 100)
        self.assertEqual(sum(r["stop"] == "timeout" for r in runs), 6)
