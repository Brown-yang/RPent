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
from unittest.mock import Mock, patch

from taskgraph import handover, knowledge, online, run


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
    def test_recording_tracks_camera_callbacks_and_preserves_outcome(self) -> None:
        task = Mock()
        image = Mock(shape=(240, 320, 3))
        task.cameras.get_rgb.return_value = {"head_camera": {"rgb": image}}
        cv2 = Mock()
        writer = cv2.VideoWriter.return_value
        writer.isOpened.return_value = True
        outcome = {"grasp": True, "handoff": False, "goal": False}

        def execute(robot, donor, receiver):
            self.assertEqual((donor, receiver), ("low", "high"))
            robot._take_picture()
            return outcome

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"cv2": cv2}),
            patch.object(handover, "_state", return_value={"box": [1, 2, 3]}),
            patch.object(handover, "execute", execute),
        ):
            output = Path(tmp) / "trial.json"
            result = handover._record_trial(
                task, {"donor": "low", "receiver": "high"}, output
            )
            self.assertIs(result, outcome)
            lines = output.with_suffix(".jsonl").read_text().splitlines()
            self.assertEqual([json.loads(s)["frame"] for s in lines], [0, 1, 2])
            self.assertEqual(writer.write.call_count, len(lines))
            writer.release.assert_called_once()
            self.assertEqual(
                cv2.VideoWriter.call_args.args[0], str(output.with_suffix(".mp4"))
            )

    def test_graph_advice_and_optional_fields(self) -> None:
        advice = online.graph_advice()
        for receiver, donor in (("low", "high"), ("high", "low")):
            self.assertIn(f"on the {receiver} band, prefer the {donor} band", advice)
        schema = {
            "required": ["xyz"],
            "properties": {
                "xyz": {"type": ["array", "null"]},
                "quat": {"type": ["array", "null"], "default": None},
            },
        }
        fields = online._optional_fields(schema)["properties"]
        self.assertEqual(fields["quat"]["type"], "array")
        self.assertNotIn("default", fields["quat"])
        self.assertEqual(fields["xyz"], schema["properties"]["xyz"])
        self.assertIn("default", schema["properties"]["quat"])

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
