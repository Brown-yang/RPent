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


"""Offline contract tests for the TaskGraph P0 design, control and evidence."""

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from taskgraph import handover
from taskgraph.online import frozen_choices
from taskgraph.p0 import evidence, online, protocol, server, sim
from taskgraph.p0.__main__ import collect, main


def _contact(name, z, separation=-0.001):
    return NS(
        bodies=[NS(entity=NS(name=n)) for n in ("box", name)],
        points=[NS(position=[0.0, 0.0, z], separation=separation)],
    )


class ContactTests(unittest.TestCase):
    def test_rotated_block_and_mixed_contacts(self):
        pose = [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0]
        p = evidence.local_point(pose, [1.0, 2.0, 2.93])
        self.assertEqual(evidence.region([p]), "high")
        q = evidence.local_point([1, 2, 3, 1, 0, 1, 0], [0.93, 2.0, 3.0])
        self.assertAlmostEqual(q[2], -0.07)
        self.assertEqual(evidence.region([p, q]), "boundary")
        self.assertEqual(evidence.region([[0, 0, 0.035]]), "boundary")
        self.assertEqual(evidence.region([[0, 0, 0.002]]), "middle")
        with self.assertRaises(ValueError):
            evidence.local_point([0] * 7, [1, 2, 3])

    def test_filter_non_gripper_absent_and_unreadable(self):
        pose = [0, 0, 0, 1, 0, 0, 0]
        links = {"left": {"l"}, "right": {"r"}}
        scene = NS(
            get_contacts=lambda: [
                _contact("table", 0),
                _contact("l", 0.07),
                _contact("r", -0.07, 0.01),
            ]
        )
        actual = evidence.contacts(scene, links, pose)
        self.assertEqual(evidence.region(actual["left"]), "high")
        self.assertEqual(evidence.region(actual["right"]), "none")
        scene.get_contacts = lambda: [_contact("r", math.nan)]
        self.assertIsNone(evidence.contacts(scene, links, pose)["right"])
        scene.get_contacts = lambda: None
        self.assertEqual(
            evidence.contacts(scene, links, pose), {"left": None, "right": None}
        )

    def test_first_attempt_lift_and_retry(self):
        attempt = evidence.Attempt(0.8)
        for i, (opening, band, z) in enumerate(
            [
                (1, "none", 0.8),
                (0, "middle", 0.8),
                (0, "low", 0.9),
                (0, "low", 0.9),
                (0, "low", 0.9),
                (1, "none", 0.9),
                (0, "high", 1.0),
            ]
        ):
            attempt.sample({"frame": i, "action": i + 1}, opening, [0, 0, z], band)
        r = attempt.result()
        self.assertEqual(r["first_close"]["frame"], 1)
        self.assertEqual(r["first_contact"]["region"], "middle")
        self.assertEqual(r["stable_hold"]["action"], 5)
        self.assertEqual(r["measured"], "low")

    def test_missing_frames_do_not_count_as_misses(self):
        for band in ("none", "unknown"):
            a = evidence.Attempt(0.8)
            a.sample({"frame": 0}, 1.0, [0, 0, 0.8], "none")
            self.assertEqual(a.result()["measured"], "unknown")
            a.sample({"frame": 1}, 0.1, [0, 0, 0.8], band)
            self.assertEqual(a.result()["measured"], band)
            self.assertIsNone(a.result()["stable_hold"])


def _trials(n=1):
    return [
        {
            **r,
            "init_hash": str(r["seed"]),
            "asset_revision": "test",
            "version": "1",
            "frames": 5,
            "grasp": True,
            "handoff": True,
            "goal": False,
        }
        for r in protocol.design("passage", n)
    ]


class DesignTests(unittest.TestCase):
    def test_frozen_grid_and_prefix(self):
        rows = protocol.design("passage", 12)
        self.assertEqual(len({r["id"] for r in rows}), 144)
        self.assertEqual(rows[:12], protocol.design("passage", 1))
        self.assertEqual({r["receiver"] for r in rows}, {"low"})
        for seed in range(240000, 240012):
            subset = [r for r in rows if r["seed"] == seed]
            self.assertEqual(len({r["offset_mm"] for r in subset}), 1)
            self.assertEqual([r["order"] for r in subset], list(range(12)))
        self.assertEqual(len(protocol.design("all", 1)), 26)
        with self.assertRaises(ValueError):
            protocol.design("passage", 13)

    def test_ties_all_failures_reversals_and_repeatability(self):
        rows = _trials(2)
        for r in rows:
            winner = "high" if r["condition"] == "right" else "middle"
            r["goal"] = r["seed"] == 240000 and r["commanded"] == winner
        detail, s = protocol.headroom(rows)
        self.assertEqual(len(detail), 4)
        self.assertEqual(s["mean_gap"], 0.25)
        self.assertEqual(s["ties"], 2)
        self.assertEqual(s["unique_pairs"], 1)
        self.assertEqual(s["reversals"], 1)
        self.assertEqual(s["disjoint_winner_rate"], 0.5)
        self.assertEqual(s["repeat_agreement"], 1)
        rows[-1]["goal"] = True
        self.assertAlmostEqual(protocol.headroom(rows)[1]["repeat_agreement"], 11 / 12)
        _, zero = protocol.headroom(_trials())
        self.assertTrue(zero["revisit_design"])
        self.assertIsNone(zero["reversal_rate"])

    def test_reject_invalid_or_unmatched_rows(self):
        rows = _trials()
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                protocol.headroom(bad)
        for change in (
            {"init_hash": "moved"},
            {"asset_revision": "other"},
            {"goal": 1},
            {"handoff": False, "goal": True},
            {"receiver": "high"},
        ):
            with self.assertRaises(ValueError):
                protocol.headroom([{**rows[0], **change}, *rows[1:]])

    def test_four_arm_matching_independent_rules(self):
        rows = protocol.online_design(100001, "low", frozen_choices())
        arms = {r["arm"]: r for r in rows}
        self.assertEqual(set(arms), set(protocol.ARMS))
        self.assertIsNone(arms["base"]["recommended"])
        self.assertIsNone(arms["graph_text"]["commanded"])
        self.assertEqual(
            arms["graph_text"]["recommended"], arms["graph_direct"]["commanded"]
        )
        changed = protocol.online_design(100001, "low", {"low": "low"})
        choices = {r["arm"]: r["commanded"] for r in changed}
        self.assertEqual(choices["graph_direct"], "low")
        self.assertEqual(choices["geometry_direct"], "high")

    def test_requires_explicit_paid_switch(self):
        with (
            patch.object(sys, "argv", ["p0", "online", "--out", "unused"]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as err,
        ):
            main()
        self.assertEqual(err.exception.code, 2)

    def test_native_verdict_overrides_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "rpent" / "test"
            path.mkdir(parents=True)
            for native in (False, None, True):
                protocol.save_json(
                    path / "task.json",
                    {
                        "task": {
                            "result": {
                                "data": {
                                    "finish_result": {"solved": True},
                                    "environment_success": native,
                                }
                            }
                        }
                    },
                )
                self.assertIs(online.verdict(root)["native"], native)


class _Task:
    """Small external simulator double with distinct grippers and contact manifolds."""

    def __init__(self):

        self.np = np
        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = True
        self.need_plan = True
        self.block_middle_pose = [0, 0, 0.9, 0, 1, 0, 0]
        self.pos = np.array([0.0, 0.0, 0.842])
        self.goals = [1.0, 1.0]
        self.z = 0.07
        self.box = NS(
            get_pose=lambda: NS(p=self.pos, q=[1.0, 0.0, 0.0, 0.0]),
            get_contact_point=self.point,
            get_functional_point=lambda *_: self.target(),
        )
        self.target_box = NS(
            get_pose=self.target, get_functional_point=lambda *_: self.target()
        )
        self.robot = NS(
            get_left_arm_real_jointState=lambda: [0.0] * 6 + [self.goals[0]],
            get_right_arm_real_jointState=lambda: [0.0] * 6 + [self.goals[1]],
            left_fix_gripper_name=["l"],
            right_fix_gripper_name=["r"],
            left_gripper=[],
            right_gripper=[],
        )
        self.scene = NS(
            get_contacts=self.contacts, step=lambda: None, remove_entity=lambda _: None
        )
        self.cameras = NS(
            update_picture=lambda: None,
            get_rgb=lambda: {
                "head_camera": {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
            },
        )

    def target(self):
        return NS(
            p=self.np.array([0.2, 0.1, 0.74]),
            q=[0.0, 1.0, 0.0, 0.0],
            to_transformation_matrix=lambda: self.np.diag([1.0, -1.0, -1.0, 1.0]),
        )

    def point(self, i, kind):
        pose = self.np.eye(4)
        pose[2, 3] = self.pos[2] + (0.07 if i < 4 else -0.07)
        return pose

    def _update_render(self):
        pass

    def contacts(self):
        hits = []
        if self.goals[0] < 0.5:
            hits.append(_contact("l", self.pos[2] + self.z))
        if self.goals[1] < 0.5:
            hits.append(_contact("r", self.pos[2] - 0.07))
        return hits

    def grasp_actor(self, box, arm_tag, contact_point_id, **kwargs):
        z = self.point(contact_point_id[0], "matrix")[2, 3]
        return arm_tag, [
            NS(action="move", target_pose=[0.0, 0.0, z, 1.0, 0.0, 0.0, 0.0]),
            NS(action="gripper", target_gripper_pos=0.0),
        ]

    def move_by_displacement(self, arm, **kwargs):
        return arm, [
            NS(
                action="shift",
                target_pose=[0, 0, 1.0, 1, 0, 0, 0],
                shift=[kwargs.get(k, 0) for k in "xyz"],
            )
        ]

    def place_actor(self, *args, **kwargs):
        return kwargs["arm_tag"], [NS(action="place")]

    def open_gripper(self, arm):
        return arm, [NS(action="gripper", target_gripper_pos=1.0)]

    def is_left_gripper_open(self):
        return self.goals[0] == 1

    def back_to_origin(self, arm):
        return arm, []

    def move(self, *commands):
        for side, actions in commands:
            for a in actions:
                if a.action == "gripper":
                    self.goals[side == "right"] = a.target_gripper_pos
                elif a.action == "move" and side == "left":
                    self.z = a.target_pose[2] - self.pos[2]
                elif a.action == "shift" and not self.goals[0]:
                    self.pos += a.shift
                elif a.action == "place" and side == "right":
                    self.goals[1] = 1.0
                    self.eval_success = True
                for _ in range(5):
                    self.scene.step()
        return True

    def check_success(self):
        return self.eval_success

    def take_action(self, action, action_type):
        self.take_action_cnt += 1
        self.goals[0] = action[6]
        if action[0] == 1.0:
            self.pos[2] = 0.942


class _Facade:
    def __init__(self, task):
        self.task = task
        self._env = NS(_sub_env=lambda _: NS(task=task))

    def plan_arm_path(self, side, target):
        q = self.task.np.zeros((1, 6))
        q[0, 0] = float(target[2] == 1.0)
        return {"status": "Success", "position": q}

    def chunk_step(self, qpos, action_type):
        for q in qpos:
            self.task.take_action(q, action_type=action_type)
        info = {
            "robot_state": {"qpos_target14": qpos[-1]},
            "episode_status": {"take_action_cnt": self.task.take_action_cnt},
            "executed_actions": len(qpos),
        }
        empty = self.task.np.array([False])
        return {"latest": True}, None, empty, empty, info


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runtime = patch.dict(
            sys.modules, {"robotwin.envs.handover_block": NS(ArmTag=str)}
        )
        self.runtime.start()
        self.addCleanup(self.runtime.stop)

    def test_scripted_study_and_resume(self):
        cv2 = Mock()

        def simulate(row, path, *, recorder):
            r = recorder(_Task(), row, path)
            cv2.video_counts[str(path.with_suffix(".mp4"))] = r["frames"]
            return {**row, **r, "asset_revision": "fixture"}

        cv2.video_counts = {}
        cv2.VideoCapture.side_effect = lambda name: NS(
            get=lambda _: cv2.video_counts[name],
            isOpened=lambda: True,
            release=lambda: None,
        )
        rows = protocol.design("all", 1)
        with (
            patch.dict(sys.modules, {"cv2": cv2}),
            patch.object(handover, "_simulate", side_effect=simulate) as run,
            patch.object(sim, "_wall"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            collect(self.root, rows)
            collect(self.root, rows)
            self.assertEqual(run.call_count, 26)
            with self.assertRaises(ValueError):
                collect(self.root, rows[:2])
        with (
            patch.object(sys, "argv", ["p0", "report", "--out", str(self.root)]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main()
        with (self.root / "episodes.csv").open() as f:
            flat = list(csv.DictReader(f))
        self.assertEqual(len(flat), 26)
        self.assertTrue(all(r["commanded"] == r["left_measured"] for r in flat))
        self.assertTrue(
            all(r["goal"] == "True" for r in flat if r["suite"] == "passage")
        )
        self.assertTrue(
            all(
                r["native"] == "True" and r["goal"] == "False"
                for r in flat
                if r["condition"] == "rotated"
            )
        )
        self.assertTrue((self.root / "insertion_headroom.csv").is_file())
        self.assertTrue((self.root / "contact_matrix.csv").is_file())

    def test_live_prefix_is_counted_and_policy_gets_fresh_observation(self):
        task = _Task()
        row = {"seed": 100001, "commanded": "high"}
        status = {"actual_seed": 100001, "step_lim": 200}
        state = {"qpos_target14": task.np.array([0.0] * 6 + [1.0] + [0.0] * 6 + [1.0])}
        obs, info = server.observe(
            _Facade(task),
            row,
            self.root,
            {},
            {"episode_status": status, "instruction": "test", "robot_state": state},
            "fixture",
        )
        self.assertTrue(obs["latest"])
        self.assertEqual(info["episode_status"]["take_action_cnt"], 17)
        task.take_action([0.0] * 14, "qpos")
        progress = json.loads((self.root / "progress.json").read_text())
        self.assertEqual(progress["prefix_actions"], 17)
        self.assertEqual(progress["actions"], 18)
        self.assertTrue(progress["accepted"])
        self.assertEqual(progress["left"]["measured"], "high")
        self.assertIsNotNone(progress["left"]["stable_hold"])

    def test_fallback_and_no_second_paid_reset(self):
        task = _Task()
        facade = _Facade(task)
        facade.plan_arm_path = lambda *_: {"status": "Fail"}
        info = {
            "episode_status": {"actual_seed": 100001, "step_lim": 200},
            "instruction": "test",
        }
        row = {"seed": 100001, "commanded": "high"}
        obs, _ = server.observe(
            facade, row, self.root, {"original": True}, info, "fixture"
        )
        self.assertTrue(obs["original"])
        progress = json.loads((self.root / "progress.json").read_text())
        self.assertFalse(progress["accepted"])
        self.assertEqual(progress["first_failure"]["reason"], "no_path")
        self.assertEqual(progress["prefix_actions"], 0)
        task.take_action([0.0] * 14, "qpos")
        recovered = json.loads((self.root / "progress.json").read_text())
        measured = protocol.measurements(
            {
                **row,
                **recovered,
                "id": "test",
                "receiver": "low",
                "recommended": "high",
                "native": False,
            }
        )
        self.assertEqual(measured["left_measured"], "high")
        self.assertIsNone(measured["hit"])
        self.assertEqual(measured["treatment_measured"], "unknown")
        task.take_action_cnt = 0
        with self.assertRaises(RuntimeError):
            server.observe(facade, row, self.root, {}, info, "fixture")

    def test_matched_online_table_and_budget_guard(self):
        rows = protocol.online_design(100002, "low", frozen_choices())
        for r in rows:
            path = self.root / r["id"]
            path.mkdir()
            task = _Task()
            info = {
                "episode_status": {"actual_seed": 100002, "step_lim": 200},
                "instruction": "test",
                "robot_state": {
                    "qpos_target14": np.array([0.0] * 6 + [1.0] + [0.0] * 6 + [1.0])
                },
            }
            server.observe(_Facade(task), r, path, {}, info, "fixture")
            progress = json.loads((path / "progress.json").read_text())
            result = {
                **r,
                **progress,
                "seconds": 5,
                "version": "v",
                "native": False,
                "stop": "timeout",
                "returncode": 1,
                "task_file": "rpent/task.json",
                "endpoint": "localhost:1",
                "usage": {},
                "planner_finish": False,
                "vla_calls": 0,
                "vla_actions": 0,
                "planner": "qwen",
                "memory": "frozen",
                "max_tokens": 16384,
                "deadline_s": 1200,
            }
            protocol.save_json(path / "trial.json", result)
        summary = online.report(self.root, rows)
        self.assertTrue(summary["same_direct_choice"])
        self.assertTrue(summary["graph_direct_hit"])
        self.assertIsNone(summary["graph_text_hit"])
        self.assertEqual(summary["nonzero_exits"], 4)
        result["deadline_s"] = 60
        protocol.save_json(path / "trial.json", result)
        with self.assertRaises(ValueError):
            online.report(self.root, rows)

    def test_gate_collision_overrides_center_crossing(self):
        task = _Task()
        task.pos[2] = 0.942
        scene = sim._SamplingScene(
            NS(step=lambda: None, get_contacts=lambda: [_contact("p0_gate_-1", 0.942)]),
            lambda: None,
        )
        scene.gate = (0.0, 0.0, 0.842, task)
        scene.step()
        self.assertTrue(scene.crossed)
        self.assertTrue(scene.collision)

    def test_missing_video_frame_stops_resume(self):
        from taskgraph.p0.__main__ import _check_stream

        (self.root / "events.jsonl").write_text(
            '{"event":"frame","frame":1}\n{"event":"end"}\n'
        )
        with self.assertRaisesRegex(ValueError, "Frame gap"):
            _check_stream(self.root, {"frames": 1, "suite": "contact"})


class NativeContactTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "SAPIEN CPU smoke requires Linux")
    def test_sapien_manifold_on_cpu(self):
        try:
            import sapien
        except ModuleNotFoundError as exc:
            if exc.name != "sapien":
                raise
            self.skipTest("SAPIEN is installed in the RoboTwin environment")
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        scene.set_timestep(1 / 250)
        for name, z in (("finger", 0.0), ("box", 0.101)):
            builder = scene.create_actor_builder()
            builder.add_box_collision(
                half_size=[0.03, 0.03, 0.10 if name == "box" else 0.001]
            )
            builder.set_initial_pose(sapien.Pose([0.0, 0.0, z]))
            build = builder.build_static if name == "finger" else builder.build
            actor = build(name=name)
        for _ in range(60):
            scene.step()
        pose = actor.get_pose()
        points = evidence.contacts(
            scene, {"left": {"finger"}, "right": {"other"}}, [*pose.p, *pose.q]
        )
        self.assertEqual(evidence.region(points["left"]), "low")
        self.assertEqual(evidence.region(points["right"]), "none")
