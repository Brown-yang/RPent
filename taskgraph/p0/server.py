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


"""Instrument only the P0 child process of RPent's own RoboTwin environment."""

import json
import os
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

from taskgraph.handover import _zones
from taskgraph.p0.evidence import Trace
from taskgraph.p0.protocol import save_json
from taskgraph.p0.sim import grasp


def direct_prefix(
    facade: Any, trace: Trace, band: str, observation: dict, info: dict
) -> dict:
    """Execute a single privileged grasp and lift through counted native waypoints."""
    import numpy as np
    from robotwin.envs.handover_block import ArmTag

    task = trace.task
    arm = ArmTag("left")
    trace.stage = "direct_grasp"
    trace.info["accepted"] = False
    trace.emit("command", band=band)
    _, actions = grasp(task, arm, band, _zones(task.box))
    if not actions:
        trace.fail("no_grasp_pose")
        return observation

    def send(qpos):
        nonlocal observation
        observation, _, done, cut, step = facade.chunk_step(qpos, action_type="qpos")
        info.update(
            robot_state=step["robot_state"], episode_status=step["episode_status"]
        )
        if done.any() or cut.any() or step["executed_actions"] != len(qpos):
            trace.fail("prefix_terminated")
            return False
        return True

    def reach(target):
        path = facade.plan_arm_path("left", target)
        if path["status"] != "Success":
            trace.fail("no_path")
            return False
        points = path["position"]
        if points is None or not len(points):
            raise ValueError("Native planner returned an empty successful path")
        # Bound native actions per reach while retaining the final target.
        if len(points) > 25:
            points = points[np.linspace(0, len(points) - 1, num=25, dtype=int)]
        waypoints = np.tile(info["robot_state"]["qpos_target14"], (len(points), 1))
        waypoints[:, :6] = points
        return send(waypoints)

    for action in actions:
        if action.action == "move":
            if not reach(action.target_pose):
                return observation
        else:
            close = np.tile(info["robot_state"]["qpos_target14"], (12, 1))
            close[:, 6] = np.linspace(close[0, 6], action.target_gripper_pos, 12)
            if not send(close):
                return observation
            trace.info["accepted"] = bool(trace.attempts["left"].closed)
    trace.stage = "direct_lift"
    lift = task.move_by_displacement(arm, z=0.1)[1][0]
    if reach(lift.target_pose):
        # These settle actions also count against the episode limit.
        send(np.tile(info["robot_state"]["qpos_target14"], (3, 1)))
        if not trace.attempts["left"].hold:
            trace.fail("left_hold_failed")
    return observation


def observe(
    facade: Any, row: dict, path: Path, observation: dict, info: dict, revision: str
) -> tuple:
    """Attach measurements to the actual reset task before the first policy action."""
    task = facade._env._sub_env(0).task
    if info["episode_status"]["actual_seed"] != row["seed"] or task.take_action_cnt:
        raise ValueError("P0 requires a fresh reset at the planned seed")
    events = path / "events.jsonl"
    if events.exists():
        raise RuntimeError(f"Repeated reset would mix episodes in {path}")
    trace = Trace(task, events, row)
    trace.info.update(
        asset_revision=revision,
        instruction=info["instruction"],
        step_limit=info["episode_status"]["step_lim"],
        prefix_actions=0,
    )
    trace.capture()
    take = task.take_action

    def measured(action, action_type="qpos"):
        before = task.take_action_cnt
        take(action, action_type=action_type)
        if before == task.take_action_cnt:
            return
        trace.action = int(task.take_action_cnt)
        trace.capture(
            action_type=action_type,
            vector=list(map(float, action)),
            eval_success=bool(task.eval_success),
        )
        left = trace.attempts["left"]
        if left.ended and not left.hold:
            trace.fail("first_grasp_released_without_hold")
        if trace.stage == "policy":
            save_json(path / "progress.json", trace.summary())

    task.take_action = measured
    start = monotonic()
    if row["commanded"]:
        observation = direct_prefix(facade, trace, row["commanded"], observation, info)
        # Freeze attribution here, before any recovery action by the policy.
        trace.info["prefix_left"] = trace.attempts["left"].result()
    trace.info.update(prefix_actions=trace.action, prefix_seconds=monotonic() - start)
    trace.stage = "policy"
    trace.emit("policy_start", **trace.info)
    save_json(path / "progress.json", trace.summary())
    return observation, info


def main() -> None:
    """Run the unchanged facade and RPC transport with an experiment-local reset hook."""
    from robotwin.assets import validate_root

    from components.sim.robotwin import env_server

    path = Path(os.environ["TASKGRAPH_P0_TRIAL"])
    row = json.loads((path / "design.json").read_text())["row"]
    revision = validate_root(os.environ["ROBOTWIN_ASSETS_PATH"])["revision"]
    reset = env_server.RoboTwinEnvFacade.reset

    def instrumented(facade):
        obs, info = reset(facade)
        return observe(facade, row, path, obs, info, revision)

    with patch.object(env_server.RoboTwinEnvFacade, "reset", instrumented):
        env_server.main()


if __name__ == "__main__":
    main()
