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

"""CPU checks for graph semantics, online action provenance and split isolation."""

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from taskgraph.p1 import agent, graph, launcher, runtime, study
from taskgraph.p1.__main__ import main
from taskgraph.p1.graph import BLOCK, INSERT, MIC, STACK


def _spec(task=BLOCK, **changes):
    first = next(
        x
        for x in study.design("assembly" if task == INSERT else "pilot", 1)
        if x["method"] == "graph" and x["task"] == task
    )
    return {**first, **_settings(), **changes}


def _settings():
    return {
        "control": "language",
        "minimum": 3,
        "endpoint": "localhost:19286",
        "planner": "structured",
        "checkpoint": "test",
        "horizon": 5,
        "max_actions": 10,
        "retries": 1,
        "timeout": 1200,
    }


def _read(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


class _Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        graph.initialize(self.db)
        graph.load_release(self.db)


class GraphTest(_Test):
    def test_frozen_training_and_evidence(self):
        seeds = self.db.execute(
            "SELECT count(*),min(seed),max(seed),sum(handoff) FROM trials"
        ).fetchone()
        self.assertEqual(seeds, (24, 220000, 220005, 12))
        q = graph.query(self.db, BLOCK, "low")
        self.assertEqual(q["donor"], "high")
        self.assertEqual(q["candidates"]["low"]["rejection"], "receiver_conflict")
        high = q["candidates"]["high"]
        self.assertEqual(high["score"], 7 / 8)
        self.assertEqual(len(high["evidence"]), 6)
        p = self.db.execute(
            "SELECT provenance FROM trials WHERE id=?", (high["evidence"][0],)
        ).fetchone()[0]
        self.assertEqual(json.loads(p)["coverage"], "summary_only")
        self.assertFalse(self.db.execute("SELECT 1 FROM events").fetchall())

    def test_insert_propagates_across_four_skills(self):
        q = graph.query(self.db, INSERT, None)
        self.assertEqual(q["steps"], ["grasp", "handoff", "align", "insert"])
        self.assertEqual(q["roles"]["align"], "receiver")
        self.assertEqual((q["receiver"], q["donor"]), ("high", "low"))
        self.assertIn(
            [
                "skill:insert_block/insert",
                "receiver_must_leave_free",
                "region:block/low",
            ],
            q["path"],
        )
        self.assertEqual(
            graph.query(self.db, INSERT, "low")["reason"], "insertion_end_occupied"
        )
        self.assertEqual(
            graph.query(self.db, INSERT, "low", allow_rebind=True)["receiver"], "high"
        )
        self.db.execute(
            "UPDATE edges SET dst='region:block/high' WHERE rel='receiver_must_leave_free'"
        )
        alternate = graph.query(self.db, INSERT, None)
        self.assertEqual((alternate["receiver"], alternate["donor"]), ("low", "high"))

    def test_broken_path_is_not_a_flat_lookup(self):
        self.db.execute(
            "DELETE FROM edges WHERE src='skill:insert_block/align' AND rel='requires'"
        )
        self.assertEqual(
            graph.query(self.db, INSERT, "high")["reason"], "missing_dependency"
        )
        self.assertEqual(
            graph.query(self.db, INSERT, "high", method="flat")["donor"], "low"
        )
        self.db.execute("DELETE FROM edges WHERE rel='observed'")
        self.assertIsNone(graph.query(self.db, BLOCK, "low")["donor"])
        self.assertEqual(
            graph.query(self.db, BLOCK, "low", method="geometry")["donor"], "high"
        )

    def test_abstention_and_collision(self):
        for q in (
            graph.query(self.db, BLOCK, "high", minimum=7),
            graph.query(self.db, BLOCK, "low", blocked={"high": "collision"}),
            graph.query(self.db, MIC, "zone_b"),
            graph.query(self.db, STACK, None),
        ):
            self.assertIsNone(q["donor"])
        self.assertEqual(graph.query(self.db, STACK, None)["reason"], "no_handover")
        self.assertEqual(
            graph.query(self.db, BLOCK, None)["reason"], "receiver_required"
        )
        self.assertEqual(
            graph.query(self.db, INSERT, "low", method="flat")["donor"], "high"
        )

    def test_train_only(self):
        for split, seed in (("train", 240000), ("test", 250000), ("train", 100001)):
            with self.assertRaises(ValueError):
                graph.add_trial(
                    self.db,
                    {
                        "task": BLOCK,
                        "source": "lingbot",
                        "id": "spoof",
                        "seed": seed,
                        "split": split,
                    },
                    {},
                    [],
                )

    def test_prediction_is_a_reset_feature(self):
        s = {
            "receiver_tcp": [1, 0, 1],
            "anchors": {"low": [0, 0, 0], "high": [1, 0, 1]},
        }
        self.assertEqual(agent.request(BLOCK, s, None)["receiver"], "high")
        self.assertEqual(
            agent.request(BLOCK, s, "low"), {"receiver": "low", "source": "external"}
        )
        self.assertEqual(agent.request(STACK, s, None)["source"], "not_applicable")


def _state(donor="none", receiver="none", lift=False, close=False):
    return {
        "pose": [0, 0, 0.9 if lift else 0.8, 1, 0, 0, 0],
        "contacts": {"left": donor, "right": receiver},
        "anchors": {"low": [0, 0, 0.73], "middle": [0, 0, 0.8], "high": [0, 0, 0.87]},
        "grippers": {"left": 0.0 if close else 1.0, "right": float(receiver == "none")},
        "aligned": False,
        "receiver_tcp": [0, 0, 0.73],
    }


class _World:
    donor = "left"
    instruction = "Transfer the object."

    def __init__(self, spec, states=None):
        self.initial = f"{spec['task']}_{spec['seed']}"
        self.count = 0
        self.state = _state()
        self.done = self.success = self.native = False
        self.sent = []
        self.states = states or [
            _state("high", lift=True, close=True),
            _state("high", lift=True, close=True),
            _state(receiver="low", lift=True),
            _state(),
        ]
        self.blocked = Mock(return_value={})

    def observation(self):
        return {
            "views": {"head": {"rgb": np.zeros((8, 8, 3), dtype=np.uint8)}},
            "robot_state": {"tick": self.count},
        }

    def step(self, action):
        self.sent.append(action)
        self.state = self.states[self.count]
        self.count += 1
        self.done = self.native = self.success = self.count == len(self.states)


class _Model:
    def __init__(self):
        self.calls = []

    def infer(self, observation):
        self.calls.append(
            (observation["task_language"], observation["robot_state"]["tick"])
        )
        return np.array([[-0.12, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, 1.0] * 2] * 5)


class AgentTest(_Test):
    def test_graph_changes_real_inference_input(self):
        spec = _spec()
        env = _World(spec)
        model = _Model()
        row = agent.execute(self.db, spec, env, model, self.root)
        self.assertTrue(row["goal"] and row["handoff"])
        self.assertEqual([i for _, i in model.calls], [0, 2, 3])
        self.assertIn("upper end", model.calls[0][0])
        self.assertIn("release", model.calls[1][0])
        self.assertIn("blue pad", model.calls[2][0])
        self.assertEqual(row["vla_calls"], 3)
        self.assertEqual(row["adjusted"], 0)
        events = _read(self.root / "events.jsonl")
        self.assertEqual([e["executed"] for e in events[1:]], env.sent)
        decisions = _read(self.root / "decisions.jsonl")
        self.assertEqual(decisions[0]["event"], "query")
        self.assertLess(decisions[0]["action"], row["first_close"])
        self.assertEqual(decisions[1]["instruction"], model.calls[0][0])

    def test_raw_native_negative_control(self):
        spec = _spec(STACK)
        model = _Model()
        env = _World(spec)
        row = agent.execute(self.db, spec, env, model, self.root)
        env.blocked.assert_not_called()
        self.assertEqual(model.calls, [(env.instruction, 0)])
        self.assertEqual(row["abstention"], "no_handover")

    def test_wrong_region_requeries_and_preserves_first_miss(self):
        spec = _spec()
        miss = _state("low", close=True)
        env = _World(spec, [miss, miss, _state(), *_World(spec).states])
        model = _Model()
        result = agent.execute(self.db, spec, env, model, self.root)
        self.assertTrue(result["goal"])
        self.assertEqual(result["retries"], 1)
        self.assertEqual(result["first_failure"]["reason"], "wrong_band")
        self.assertEqual(result["measured"], "low")
        self.assertEqual(env.blocked.call_count, 2)
        self.assertIn("retreat", model.calls[1][0])
        self.assertEqual(
            [q["action"] for q in _read(self.root / "queries.jsonl")], [0, 3]
        )

    def test_receiver_correction_keeps_donor_closed(self):
        spec = _spec()
        hold = _state("high", lift=True, close=True)
        wrong = _state("high", "middle", lift=True, close=True)
        env = _World(
            spec, [hold, hold, wrong, wrong, hold, _state(receiver="low", lift=True)]
        )
        model = _Model()
        row = agent.execute(self.db, spec, env, model, self.root)
        self.assertEqual(row["first_failure"]["reason"], "wrong_receiver_band")
        self.assertEqual(row["retries"], 1)
        self.assertIn("Open only the right", model.calls[2][0])
        self.assertEqual(row["received"], "low")
        self.assertTrue(row["handoff"])

    def test_second_closure_cannot_improve_the_first_contact(self):
        spec = _spec(method="forced", donor="high")
        empty = _state(close=True)
        env = _World(spec, [empty, empty, _state(), *_World(spec).states])
        row = agent.execute(self.db, spec, env, _Model(), self.root)
        self.assertIsNone(row["measured"])
        self.assertEqual(row["held"], "high")
        self.assertEqual(row["first_failure"]["reason"], "empty_close")

    def test_spatial_guidance_is_bounded_and_side_specific(self):
        raw = np.array([-0.12, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, 1.0] * 2)
        out = agent.guide(raw, _state()["anchors"], "right", "high")
        self.assertAlmostEqual(out[10] - 0.8, 0.025)
        self.assertEqual(out[:10], raw[:10].tolist())
        self.assertEqual(out[11:], raw[11:].tolist())
        raw[15] = 0.0
        self.assertEqual(
            agent.guide(raw, _state()["anchors"], "right", "high"), raw.tolist()
        )

    def test_declined_advice_goes_to_native_and_bad_action_fails(self):
        spec = _spec()
        env = _World(spec)
        env.blocked.return_value = {"high": "no_path"}
        model = _Model()
        result = agent.execute(self.db, spec, env, model, self.root)
        self.assertIsNone(result["recommended"])
        self.assertEqual(model.calls[0][0], env.instruction)
        invalid = Mock()
        invalid.infer.return_value = np.full((5, 16), np.nan)
        fresh = _World(spec)
        with self.assertRaises(ValueError):
            agent.execute(self.db, spec, fresh, invalid, self.root)
        self.assertEqual(fresh.count, 0)

    def test_planner_cue_reaches_policy(self):
        spec = _spec()
        planner = Mock(return_value="controlled visual cue")
        model = _Model()
        agent.execute(self.db, spec, _World(spec), model, self.root, planner)
        self.assertEqual(model.calls[0][0], "controlled visual cue")
        self.assertEqual(planner.call_args_list[0].args[3]["donor"], "high")

    def test_paid_mode_requires_opt_in(self):
        with (
            patch.object(
                sys,
                "argv",
                ["p1", "run", "--out", "unused", "--db", "unused", "--planner", "qwen"],
            ),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main()


class StudyTest(_Test):
    def test_frozen_design(self):
        pilot = study.design("pilot", 5)
        self.assertEqual(len(pilot), 60)
        self.assertEqual({r["task"] for r in pilot}, set(graph.PILOT))
        self.assertEqual(len(study.design("train", 3)), 30)
        self.assertEqual(len(study.design("assembly", 5)), 20)
        self.assertTrue(
            all(r["receiver"] is None for r in study.design("pilot", 5, "predicted"))
        )
        self.assertEqual(study.design("pilot", 1), pilot[:12])

    def _run(self, kind, scenes=1):
        prior = self.root / "prior"
        study.build(prior)

        @contextlib.contextmanager
        def connection(spec, folder):
            env = _World(spec)
            if spec["task"] == MIC:
                env.states = [
                    _state("zone_a", lift=True, close=True),
                    _state("zone_a", lift=True, close=True),
                    _state(receiver="zone_b", lift=True),
                    _state(),
                ]
                for state in (env.state, *env.states):
                    state["anchors"] = {
                        "zone_a": [0.1, 0, 0.75],
                        "zone_b": [0.1, 0, 0.91],
                    }
            yield env, _Model(), "fixture"
            (folder / "rollout.mp4").write_bytes(b"cpu test")

        video = NS(isOpened=lambda: True, get=lambda _: 5, release=lambda: None)
        with (
            patch.object(runtime, "connect", connection),
            patch.object(
                launcher,
                "_one",
                side_effect=lambda folder, *_: launcher._worker(folder),
            ),
            patch.dict(
                sys.modules,
                {"cv2": NS(CAP_PROP_FRAME_COUNT=7, VideoCapture=lambda _: video)},
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return launcher.launch(
                self.root / kind,
                prior / "knowledge.sqlite",
                kind,
                scenes,
                "external",
                _settings(),
            )

    def test_train_linked_frames_and_prevent_credit_for_mismatched_actions(self):
        self._run("train", 3)
        result = study.build(self.root / "trained", self.root / "train")
        self.assertEqual(result["trials"], 54)
        self.assertEqual(result["frames"], 150)
        with contextlib.closing(launcher.reader(Path(result["database"]))) as db:
            q = graph.query(db, MIC, "zone_b")
            self.assertEqual(q["donor"], "zone_a")
            self.assertIsNone(graph.query(db, MIC, "zone_a")["donor"])
            self.assertEqual(q["candidates"]["zone_a"]["support"], 3)
            ref = q["candidates"]["zone_a"]["evidence"][0]
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM events WHERE trial=?", (ref,)
                ).fetchone()[0],
                5,
            )
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM nodes")

    def test_matched_pilot_rejects_reset_drift_and_train_leak(self):
        result = self._run("pilot")
        self.assertEqual(len(result["contrasts"]), 9)
        self.assertEqual(result["trials"], 12)
        self.assertEqual(result["groups"][f"{BLOCK}/graph"]["matched_handoffs"], 1)
        self.assertGreater(result["groups"][f"{BLOCK}/graph"]["guided_calls"], 0)
        self.assertEqual(result["groups"][f"{BLOCK}/native"]["guided_calls"], 0)
        self.assertEqual(result["groups"][f"{STACK}/graph"]["guided_calls"], 0)
        self.assertTrue((self.root / "pilot" / "pilot_pairs.csv").is_file())
        with self.assertRaises(ValueError):
            study.build(self.root / "reject", self.root / "pilot")
        file = next((self.root / "pilot").glob("*/trial.json"))
        data = json.loads(file.read_text())
        data["initial"] = "different"
        file.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            study.report(self.root / "pilot")

    def test_summary_checks_that_the_recommendation_reached_the_policy(self):
        self._run("smoke")
        trial = next((self.root / "smoke").glob("*_graph/trial.json"))
        data = json.loads(trial.read_text())
        file = trial.parent / "decisions.jsonl"
        rows = _read(file)
        first = next(r for r in rows if r["event"] == "call_lingbot")
        first["instruction"] = data["instruction"]
        file.write_text("".join(json.dumps(r) + "\n" for r in rows))
        data["files"] = study.evidence_hashes(trial.parent)
        trial.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "first LingBot instruction"):
            study.report(self.root / "smoke")

    def test_build_refuses_study_and_unrelated_database(self):
        target = self.root / "knowledge.sqlite"
        target.write_bytes(b"previous data")
        with self.assertRaises(ValueError):
            study.build(self.root)
        self.assertEqual(target.read_bytes(), b"previous data")
        (self.root / "manifest.json").write_text("{}")
        with self.assertRaises(ValueError):
            study.read_study(self.root, training=True)

    def test_corrupted_evidence_not_ingested(self):
        self._run("train")
        file = next((self.root / "train").glob("*/events.jsonl"))
        file.write_text("")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            study.build(self.root / "bad", self.root / "train")
        self.assertFalse((self.root / "bad" / "knowledge.sqlite").exists())

    def test_assembly_report_separate_and_resume(self):
        self._run("assembly")
        first = next((self.root / "assembly").glob("*/trial.json"))
        before = first.stat().st_mtime_ns
        self._run("assembly")
        self.assertEqual(first.stat().st_mtime_ns, before)
        self.assertTrue((self.root / "assembly" / "assembly_pairs.csv").is_file())
        self.assertFalse((self.root / "assembly" / "pilot_pairs.csv").exists())


class TransportTest(_Test):
    def test_rpent_lingbot_payload_carries_graph_instruction_and_all_cameras(self):
        from components.models.lingbot.client import LingBotVLAClient
        from components.models.lingbot.contracts import vla_runtime_contract

        model = LingBotVLAClient("localhost", 19286)
        policy = Mock()
        policy.get_server_metadata.return_value = vla_runtime_contract()
        policy.infer.return_value = {"action": np.zeros((3, 16))}
        views = {
            key: {"rgb": np.full((4, 4, 3), i, dtype=np.uint8)}
            for i, key in enumerate(("head", "left_wrist", "right_wrist"))
        }
        robot = {
            arm + "_eef_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            for arm in ("left", "right")
        }
        robot.update(left_gripper=1.0, right_gripper=1.0)
        env = _World(_spec())
        env.observation = lambda: {"views": views, "robot_state": robot}
        with patch.object(model._transport, "_get_policy", return_value=policy):
            model.validate_contract(vla_runtime_contract())
            result = agent.execute(self.db, _spec(), env, model, self.root)
        sent = policy.infer.call_args_list[0].args[0]
        self.assertIn("upper end", sent["task"])
        self.assertEqual(sent["observation.state"].shape, (16,))
        self.assertEqual(sent["observation.images.cam_high"][0, 0, 0], 0)
        self.assertEqual(sent["observation.images.cam_left_wrist"][0, 0, 0], 1)
        self.assertEqual(sent["observation.images.cam_right_wrist"][0, 0, 0], 2)
        self.assertEqual(result["vla_calls"], policy.infer.call_count)

    def test_contact_identity_with_duplicate_actor_names(self):
        a, b = NS(name="box", id=1), NS(name="box", id=2)

        def contact(actor):
            return NS(
                bodies=[NS(entity=actor), NS(entity=NS(name="left_finger"))],
                points=[NS(position=[0.0, 0.0, 0.07], separation=-0.001)],
            )

        points = runtime._contacts(
            NS(get_contacts=lambda: [contact(a), contact(b)]),
            NS(actor=b),
            {"left": {"left_finger"}, "right": {"right_finger"}},
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        )
        self.assertEqual(points["left"], [[0.0, 0.0, 0.07]])
        self.assertEqual(points["right"], [])

    def test_native_microphone_centroids(self):
        centers = {"zone_a": [0.08, 0.0, 0.0], "zone_b": [-0.08, 0.0, 0.0]}
        self.assertEqual(runtime._mic_band([[0.09, 0.02, 0.0]], centers), "zone_a")
        self.assertEqual(runtime._mic_band([[0.0, 0.0, 0.0]], centers), "boundary")
        self.assertEqual(runtime._mic_band([], centers), "none")
        self.assertEqual(runtime._mic_band(None, centers), "unknown")
