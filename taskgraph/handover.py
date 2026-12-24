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

"""Run the scripted 2x2 handover intervention in the RPent RoboTwin runtime."""

import argparse
import hashlib
import itertools
import json
import os
import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

ZONES = ("low", "high")
CELLS = tuple(itertools.product(ZONES, repeat=2))


def design(start: int, count: int) -> list[dict]:
    """Randomize within scenes independently so interrupted runs can resume."""
    if start < 0 or count < 1:
        raise ValueError("Expected nonnegative start and positive scene count")
    rows = []
    for seed in range(start, start + count):
        order = list(CELLS)
        random.Random(seed).shuffle(order)
        for donor, receiver in order:
            rows.append({"seed": seed, "donor": donor, "receiver": receiver})
    return rows


def _state(task: Any) -> dict:
    def pose(obj):
        value = obj.get_pose()
        return list(map(float, [*value.p, *value.q]))

    return {
        "box": pose(task.box),
        "target": pose(task.target_box),
        "left": list(map(float, task.robot.get_left_arm_real_jointState())),
        "right": list(map(float, task.robot.get_right_arm_real_jointState())),
    }


def _zones(box: Any) -> dict:
    # Identify the two sets once in the initial, upright pose, before transfer.
    heights = sorted(
        (float(box.get_contact_point(i, "matrix")[2, 3]), i) for i in range(8)
    )
    if heights[4][0] - heights[3][0] < 0.005:
        raise ValueError("Expected two separated contact bands on the long block")
    return {zone: [i for _, i in heights[k : k + 4]] for zone, k in zip(ZONES, [0, 4])}


def _stable_hold(task: Any, floor: float, arm: str) -> bool:
    import numpy as np

    points = []
    for _ in range(12):
        task.scene.step()
        points.append(task.box.get_pose().p.copy())
    links = getattr(task.robot, arm + "_gripper")
    names = {joint.child_link.get_name() for joint, _, _ in links}
    names.update(getattr(task.robot, arm + "_fix_gripper_name"))
    touching = any(
        {body.entity.name for body in contact.bodies} == {"box", name}
        for contact in task.scene.get_contacts()
        if contact.points
        for name in names
    )
    return bool(
        min(x[2] for x in points) > floor + 0.025
        and np.linalg.norm(points[-1] - points[0]) < 0.003
        and touching
    )


def execute(task: Any, donor: str, receiver: str) -> dict:
    """Run one native expert variant and log nested stage labels."""
    from robotwin.envs.handover_block import ArmTag

    if not task.need_plan:
        raise RuntimeError("Expert pilot needs native online planning (need_plan=True)")
    before = _state(task)
    digest = hashlib.sha256(
        json.dumps(
            {k: [round(x, 5) for x in v] for k, v in before.items()}, sort_keys=True
        ).encode()
    ).hexdigest()
    zones = _zones(task.box)
    result = {
        "initial": before,
        "init_hash": digest,
        "contacts": zones,
        "grasp": False,
        "handoff": False,
        "goal": False,
    }
    a = ArmTag("left")
    b = ArmTag("right")
    floor = before["box"][2]

    def grasp(arm, zone):
        return task.grasp_actor(
            task.box,
            arm_tag=arm,
            pre_grasp_dis=0.07,
            grasp_dis=0.0,
            contact_point_id=zones[zone],
        )

    task.move(grasp(a, donor))
    task.move(task.move_by_displacement(a, z=0.1))
    result["after_grasp"] = _state(task)
    if not task.plan_success or not _stable_hold(task, floor, "left"):
        return result
    result["grasp"] = True
    task.move(
        task.place_actor(
            task.box,
            target_pose=task.block_middle_pose,
            arm_tag=a,
            functional_point_id=0,
            pre_dis=0,
            dis=0,
            is_open=False,
            constrain="free",
        )
    )
    task.move(grasp(b, receiver))
    task.move(task.open_gripper(a))
    task.move(task.move_by_displacement(a, z=0.1, move_axis="arm"))
    result["after_release"] = _state(task)
    if (
        not task.plan_success
        or not task.is_left_gripper_open()
        or not _stable_hold(task, floor, "right")
    ):
        return result
    result["handoff"] = True
    task.move(
        task.back_to_origin(a),
        task.place_actor(
            task.box,
            target_pose=task.target_box.get_functional_point(1, "pose"),
            arm_tag=b,
            functional_point_id=0,
            pre_dis=0.05,
            dis=0,
            constrain="align",
            pre_dis_axis="fp",
        ),
    )
    for _ in range(12):
        task.scene.step()
    result["final"] = _state(task)
    result["goal"] = bool(task.plan_success and task.check_success())
    return result


def _record_trial(task: Any, row: dict, output: Path) -> dict:
    import cv2

    writer = None
    frame = 0
    with output.with_suffix(".jsonl").open("w") as trajectory:

        def capture(reward=None):
            nonlocal writer, frame
            task._update_render()
            task.cameras.update_picture()
            rgb = task.cameras.get_rgb()["head_camera"]["rgb"]
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(output.with_suffix(".mp4")),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    25,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video writer for {output}")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            trajectory.write(
                json.dumps(dict(frame=frame, **_state(task)), allow_nan=False) + "\n"
            )
            frame += 1

        # RoboTwin invokes this hook at motion boundaries and every ten simulation steps.
        task.save_freq = 10
        task._take_picture = capture
        try:
            capture()
            result = execute(task, row["donor"], row["receiver"])
            capture()
            return result
        finally:
            if writer is not None:
                writer.release()


def _simulate(row: dict, output: Path, *, recorder: Callable = _record_trial) -> dict:
    import yaml
    from robotwin.assets import validate_root
    from robotwin.config import load_task_config

    assets = validate_root(
        os.getenv("ROBOTWIN_ASSETS_PATH", str(Path.home() / ".robotwin/assets"))
    )
    os.environ["ASSETS_PATH"] = assets["root"]
    from robotwin.envs.handover_block import handover_block

    path = Path(assets["root"]) / "assets/embodiments/aloha-agilex"
    config = yaml.safe_load((path / "config.yml").read_text())
    options = load_task_config("demo_clean")
    options.update(
        task_name="handover_block",
        seed=row["seed"],
        now_ep_num=row["seed"],
        planner_backend="curobo",
        need_plan=True,
        dual_arm_embodied=True,
        left_robot_file=str(path),
        right_robot_file=str(path),
        left_embodiment_config=config,
        right_embodiment_config=config,
        save_data=False,
        save_freq=None,
        eval_video_log=False,
        render_freq=0,
    )
    random.seed(row["seed"])
    task = handover_block()
    try:
        task.setup_demo(**options)
        return dict(
            row,
            asset_revision=assets["revision"],
            **recorder(task, row, output),
        )
    finally:
        task.close_env(clear_cache=True)


def paired(rows: list[dict]) -> dict:
    """Compute complete-scene contrasts and a scene-level bootstrap interval."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["seed"]]
        key = (r["donor"], r["receiver"])
        if key in group or key not in CELLS:
            raise ValueError(f"Unexpected branch {r['seed']} {key}")
        outcomes = [r[k] for k in ("grasp", "handoff", "goal")]
        if any(type(x) is not bool for x in outcomes) or outcomes != sorted(
            outcomes, reverse=True
        ):
            raise ValueError(f"Invalid nested outcomes {outcomes}")
        group[key] = r
    if not groups:
        raise ValueError("No recorded scenes")
    for seed, g in groups.items():
        if (
            len(g) != 4
            or len({(r["init_hash"], r["asset_revision"]) for r in g.values()}) != 1
        ):
            raise ValueError(f"Incomplete or unmatched scene {seed}")
    summary = {"scenes": len(groups), "branches": len(rows)}
    for k in ("grasp", "handoff", "goal"):
        diffs = []
        for g in groups.values():
            ll, lh, hl, hh = [int(g[key][k]) for key in CELLS]
            diffs.append((lh + hl - ll - hh) / 2)
        rng = random.Random(2026)
        intervals = (
            sorted(
                statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)
            )
            if len(diffs) > 1
            else []
        )
        summary[k] = {
            **{
                f"{a}_{b}": statistics.mean(g[(a, b)][k] for g in groups.values())
                for a, b in CELLS
            },
            "opposite_minus_same": statistics.mean(diffs),
            "bootstrap95": [intervals[49], intervals[1949]] if intervals else None,
        }
    return summary


def main() -> None:
    """Create a design or run/resume the scripted simulation pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["design", "simulate", "report"])
    parser.add_argument("--start", type=int, default=210000)
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("logs/handover"))
    args = parser.parse_args()
    rows = design(args.start, args.scenes)
    if args.mode == "design":
        for row in rows:
            print(json.dumps(row))
        return
    args.out.mkdir(exist_ok=True, parents=True)
    data = []
    for r in rows:
        p = args.out / "{seed}_{donor}_{receiver}.json".format(**r)
        if args.mode == "simulate" and not p.exists():
            record = _simulate(r, p)
            temp = p.with_suffix(".tmp")
            temp.write_text(json.dumps(record, allow_nan=False))
            temp.replace(p)
        record = json.loads(p.read_text())
        if not all(record[k] == v for k, v in r.items()):
            raise ValueError(f"Wrong branch in {p}")
        data.append(record)
    print(json.dumps(paired(data), indent=2))


if __name__ == "__main__":
    main()
