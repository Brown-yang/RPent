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


"""Native RoboTwin grasps, passage fixtures and oriented placement probes."""

import math
from pathlib import Path
from typing import Any

from taskgraph.handover import _zones
from taskgraph.p0.evidence import BANDS, Trace


def grasp(task: Any, arm: Any, band: str, zones: dict) -> tuple:
    """Use the native contacts, translating both approach poses for the middle grasp."""
    if band not in BANDS:
        raise ValueError(f"Unknown grasp band {band}")
    command = task.grasp_actor(
        task.box,
        arm_tag=arm,
        pre_grasp_dis=0.07,
        grasp_dis=0.0,
        contact_point_id=zones["high" if band == "middle" else band],
    )
    if band == "middle":

        def center(key):
            return (
                sum(task.box.get_contact_point(i, "matrix")[:3, 3] for i in zones[key])
                / 4
            )

        offset = (center("low") - center("high")) / 2
        for action in command[1]:
            if action.action == "move":
                action.target_pose[:3] = [
                    float(p + d) for p, d in zip(action.target_pose, offset)
                ]
    return command


def _wall(scene, name, center, half, yaw=0.0):
    import sapien
    from robotwin.envs.utils.create_actor import create_entity_box

    pose = sapien.Pose(center, [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    return create_entity_box(
        scene=scene,
        pose=pose,
        half_size=half,
        color=(0.93, 0.59, 0.11),
        is_static=True,
        name=name,
    )


def _socket(scene, target, yaw):
    x, y, z = target
    for i in range(4):
        angle = yaw + i * math.pi / 2
        _wall(
            scene,
            f"p0_socket_{i}",
            [x + 0.043 * math.cos(angle), y + 0.043 * math.sin(angle), z + 0.009],
            [0.005, 0.038, 0.009],
            angle,
        )


def insertion_errors(pose: Any, target: Any, yaw: float) -> dict:
    """Score the bottom functional point and the directed x and downward z axes."""
    mat = pose.to_transformation_matrix()
    return {
        "radial_m": math.dist(pose.p[:2], target.p[:2]),
        "height_m": abs(float(pose.p[2] - target.p[2])),
        "alignment": float(mat[0, 0] * math.cos(yaw) + mat[1, 0] * math.sin(yaw)),
        "vertical": float(-mat[2, 2]),
    }


class _SamplingScene:
    """Delegate physics unchanged and sample after distinct ticks, including failed moves."""

    def __init__(self, scene, record):
        self.scene = scene
        self.record = record
        self.tick = 0
        self.gate = None
        self.crossed = False
        self.collision = False

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def step(self):
        self.scene.step()
        self.tick += 1
        if self.gate:
            x, y, z, task = self.gate
            p = task.box.get_pose().p
            self.crossed |= bool(
                abs(p[1] - y) < 0.006
                and abs(p[0] - x) < 0.026
                and z + 0.025 < p[2] < z + 0.18
            )
            for contact in self.scene.get_contacts():
                names = [b.entity.name for b in contact.bodies]
                if any(n.startswith("p0_gate") for n in names) and any(
                    p.separation <= 0 for p in contact.points
                ):
                    self.collision = True
        if self.tick % 5 == 0:
            self.record()


def _passage(task, trace, row, arm, move):
    scene = task.scene
    x0, y0, floor = trace.initial["box"][:3]
    x = x0 + (-0.055 if row["condition"] == "left" else 0.055) + row["offset_mm"] / 1000
    sign = 1 if y0 < 0.105 else -1
    y = y0 + sign * 0.090
    # Install the temporary fixture only for transit, keeping the approach unchanged.
    posts = [
        _wall(
            scene.scene,
            f"p0_gate_{s}",
            [x + s * 0.071, y, floor + 0.012],
            [0.016, 0.012, 0.108],
        )
        for s in (-1, 1)
    ]
    trace.emit("gate", center=[x, y], width_m=0.11, direction=sign)
    scene.gate = (x, y, floor, task)
    try:
        for stage, delta in (("entry", -0.080), ("cross", 0.0), ("exit", 0.080)):
            p = task.box.get_pose().p
            if not move(
                stage,
                task.move_by_displacement(arm, x=x - p[0], y=y + delta * sign - p[1]),
            ):
                return False
        pos = task.box.get_pose().p
        return bool(
            scene.crossed
            and not scene.collision
            and sign * (pos[1] - y) > 0.055
            and pos[2] > floor + 0.025
            and trace.attempts["left"].hold
        )
    finally:
        trace.emit("gate_check", crossed=scene.crossed, collision=scene.collision)
        scene.gate = None
        for post in posts:
            scene.scene.remove_entity(post)


def _execute(task, trace, row, record):
    from robotwin.envs.handover_block import ArmTag

    if not task.need_plan:
        raise RuntimeError("P0 scripted probes require cuRobo online planning")
    a, b = ArmTag("left"), ArmTag("right")
    zones = _zones(task.box)
    floor = trace.initial["box"][2]
    target = task.target_box.get_functional_point(1, "pose")
    yaw = math.pi / 4 if row["condition"] == "rotated" else 0.0
    insertion = row["suite"] == "insertion"
    result = {"grasp": False, "handoff": False, "goal": False, "constraint": None}
    if insertion:
        _socket(task.scene.scene, target.p, yaw)
        trace.emit("socket", target=list(map(float, target.p)), yaw=yaw)
    record()

    def move(stage, *commands):
        trace.stage = stage
        trace.action += 1
        trace.emit("motion")
        ok = task.move(*commands)
        record()
        if not ok or not task.plan_success:
            trace.fail("planning_failed")
            return False
        return True

    def held(side):
        points = []
        for i in range(12):
            task.scene.step()
            points.append(task.box.get_pose().p.copy())
            if i in (3, 7, 11):
                record()
        attempt = trace.attempts[side]
        if (
            min(p[2] for p in points) <= floor + 0.025
            or math.dist(points[-1], points[0]) >= 0.003
            or not attempt.hold
            or attempt.ended
            or not attempt.raised
        ):
            trace.fail(f"{side}_hold_failed")
            return False
        return True

    trace.info["accepted"] = False
    trace.emit("command", band=row["commanded"], zones=zones)
    if not move("donor", grasp(task, a, row["commanded"], zones)):
        return result
    trace.info["accepted"] = bool(trace.attempts["left"].closed)
    if not move("lift", task.move_by_displacement(a, z=0.1)) or not held("left"):
        return result
    result["grasp"] = True
    if row["suite"] == "passage":
        result["constraint"] = _passage(task, trace, row, a, move)
        if not result["constraint"] or not held("left"):
            result["constraint"] = False
            trace.fail("passage_failed")
            return result
    if not move(
        "present",
        task.place_actor(
            task.box,
            target_pose=task.block_middle_pose,
            arm_tag=a,
            functional_point_id=0,
            pre_dis=0.0,
            dis=0.0,
            is_open=False,
            constrain="free",
        ),
    ):
        return result
    if not move("receive", grasp(task, b, row["receiver"], zones)) or not move(
        "release", task.open_gripper(a)
    ):
        return result
    if not move("withdraw", task.move_by_displacement(a, z=0.1, move_axis="arm")):
        return result
    if not task.is_left_gripper_open():
        trace.fail("donor_not_open")
        return result
    if not held("right"):
        return result
    result["handoff"] = True
    alignment = {"align_axis": [math.cos(yaw), math.sin(yaw), 0.0]} if insertion else {}
    if not move(
        "insert" if insertion else "place",
        task.back_to_origin(a),
        task.place_actor(
            task.box,
            target_pose=target,
            arm_tag=b,
            functional_point_id=0,
            pre_dis=0.05,
            dis=0.0,
            constrain="align",
            pre_dis_axis="fp",
            **alignment,
        ),
    ):
        return result
    for _ in range(12):
        task.scene.step()
    record()
    if insertion:
        errors = insertion_errors(task.box.get_functional_point(0, "pose"), target, yaw)
        trace.emit("insertion_check", **errors)
        result["constraint"] = bool(
            errors["radial_m"] <= 0.008
            and errors["height_m"] <= 0.005
            and min(errors["alignment"], errors["vertical"])
            >= math.cos(math.radians(10))
        )
    result["goal"] = bool(task.check_success() and result["constraint"] is not False)
    if not result["goal"]:
        trace.fail("insertion_failed" if insertion else "placement_failed")
    return result


def record_trial(task: Any, row: dict, output: Path) -> dict:
    """Record a synchronized head-camera movie, object contacts and stage verdicts."""
    import cv2

    trace = Trace(task, output.parent / "events.jsonl", row)
    writer = None
    last_tick = -1
    original = task.scene

    def capture():
        nonlocal last_tick, writer
        if task.scene.tick == last_tick:
            return
        last_tick = task.scene.tick
        task._update_render()
        task.cameras.update_picture()
        rgb = task.cameras.get_rgb()["head_camera"]["rgb"]
        if writer is None:
            writer = cv2.VideoWriter(
                str(output.with_suffix(".mp4")),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (rgb.shape[1], rgb.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot record video for {output}")
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        trace.capture(tick=last_tick)

    task.scene = _SamplingScene(original, capture)
    try:
        stages = _execute(task, trace, row, capture)
        native = bool(task.check_success())
        trace.emit("end", **stages, native=native, **trace.summary())
        return dict(**stages, native=native, **trace.summary())
    finally:
        task.scene = original
        if writer is not None:
            writer.release()
