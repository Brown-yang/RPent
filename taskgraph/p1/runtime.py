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

"""In-process RPent RoboTwin facade with a borrowed LingBot EEF16 endpoint."""

import base64
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from taskgraph.handover import _state, _zones
from taskgraph.p0.evidence import ARMS, fingerprint, local_point, region
from taskgraph.p0.sim import _socket, grasp, insertion_errors
from taskgraph.p1.graph import BANDS, BLOCK, INSERT, MIC, OBJECTS, STACK

MIC_POINTS = {
    "zone_a": [1, 9, 10, 11, 12, 13, 14, 15],
    "zone_b": [0, 2, 3, 4, 5, 6, 7, 8],
}


def _pose(actor):
    pose = actor.get_pose()
    return list(map(float, [*pose.p, *pose.q]))


def _links(robot):
    fixed = {a: set(getattr(robot, a + "_fix_gripper_name")) for a in ARMS}
    shared = fixed["left"] & fixed["right"]
    links = {
        a: {j.child_link.get_name() for j, _, _ in getattr(robot, a + "_gripper")}
        | (fixed[a] - shared)
        for a in ARMS
    }
    if not all(links.values()) or links["left"] & links["right"]:
        raise ValueError("P1 requires separately identifiable gripper links")
    return links


def _contacts(scene, actor, links, pose):
    result = {a: [] for a in ARMS}
    hits = scene.get_contacts()
    if hits is None:
        return dict.fromkeys(ARMS)
    for hit in hits:
        a, b = (body.entity for body in hit.bodies)
        if b == actor.actor:
            a, b = b, a
        if a != actor.actor:
            continue
        for side in ARMS:
            if b.name not in links[side] or result[side] is None:
                continue
            for p in hit.points:
                if not math.isfinite(p.separation) or p.position is None:
                    result[side] = None
                    break
                if p.separation <= 0:
                    result[side].append(local_point(pose, list(map(float, p.position))))
    return result


def _mic_band(points, centers):
    if not points:
        return region(points)
    labels = set()
    for point in points:
        distances = sorted((math.dist(point, v), k) for k, v in centers.items())
        if distances[1][0] - distances[0][0] < 0.003:
            return "boundary"
        labels.add(distances[0][1])
    return next(iter(labels)) if len(labels) == 1 else "boundary"


class World:
    """Expose two logical roles and a single synchronized physics and camera timeline."""

    def __init__(self, facade: Any, spec: dict, info: dict, root: Path):
        import cv2

        self.facade = facade
        self.task = facade._env._sub_env(0).task
        self.name = spec["task"]
        self.info = info
        self.instruction = info["instruction"]
        self.count = 0
        self.done = self.native = self.success = False
        self.donor = "left"
        t = self.task
        self.links = _links(t.robot)
        if self.name == MIC:
            self.actor = t.microphone
            self.donor = str(t.grasp_arm_tag)
            self.zones = MIC_POINTS
            objects = {"mic": _pose(self.actor), "variant": [int(t.microphone_id)]}
        elif self.name == STACK:
            self.actor = t.block2
            self.zones = {}
            objects = {"red": _pose(t.block1), "green": _pose(t.block2)}
        else:
            self.actor = t.box
            self.zones = _zones(t.box)
            objects = {"box": _pose(t.box), "target": _pose(t.target_box)}
        if self.name == INSERT:
            self.target = t.target_box.get_functional_point(1, "pose")
            self.yaw = math.radians(spec["angle"])
            _socket(t.scene, self.target.p, self.yaw)
            self.instruction += f" Insert the bottom into the square socket rotated by {spec['angle']} degrees."
        self.receiver = "right" if self.donor == "left" else "left"
        if spec["split"] == "train":
            # Extra seeds have no published evaluation language. Keep the
            # base instruction fixed across all band assignments for a reset.
            self.instruction = (
                f"Pass the microphone from the {self.donor} gripper to the {self.receiver} gripper."
                if self.name == MIC
                else "Pass the red block from the left gripper to the right gripper and place it on the blue pad."
            )
        if self.name in (BLOCK, INSERT):
            self.initial = fingerprint(_state(t))
        else:
            self.initial = fingerprint(
                {
                    **objects,
                    "joints": list(map(float, info["robot_state"]["arm_qpos_real12"])),
                }
            )
        self.state = self._observe()
        rgb = self.views["head"]["rgb"]
        self.video = cv2.VideoWriter(
            str(root / "rollout.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            15,
            (rgb.shape[1], rgb.shape[0]),
        )
        if not self.video.isOpened():
            raise RuntimeError("Could not open rollout.mp4")
        self._frame()

    def _frame(self):
        import cv2

        self.video.write(cv2.cvtColor(self.views["head"]["rgb"], cv2.COLOR_RGB2BGR))

    def _observe(self):
        import numpy as np

        state = self.info["robot_state"]
        pose = _pose(self.actor)
        local = _contacts(self.task.scene, self.actor, self.links, pose)
        anchors = {}
        for band, ids in self.zones.items():
            points = [self.actor.get_contact_point(i, "matrix") for i in ids]
            if any(p is None for p in points):
                raise ValueError(f"Missing native contact annotations for {band}")
            anchors[band] = np.mean([p[:3, 3] for p in points], axis=0).tolist()
        if self.name == MIC:
            centers = {k: local_point(pose, v) for k, v in anchors.items()}
            contacts = {a: _mic_band(local[a], centers) for a in ARMS}
        elif self.name == STACK:
            contacts = dict.fromkeys(ARMS, "not_applicable")
        else:
            anchors = {
                "low": anchors["low"],
                "middle": pose[:3],
                "high": anchors["high"],
            }
            contacts = {a: region(local[a]) for a in ARMS}
        errors = {}
        if self.name == INSERT:
            errors = insertion_errors(
                self.actor.get_functional_point(0, "pose"), self.target, self.yaw
            )
        images = self.task.get_obs()["observation"]
        self.views = {
            name: {"rgb": np.asarray(images[camera]["rgb"])}
            for name, camera in (
                ("head", "head_camera"),
                ("left_wrist", "left_camera"),
                ("right_wrist", "right_camera"),
            )
        }
        return {
            "pose": pose,
            "anchors": anchors,
            "local_xyz": local,
            "contacts": contacts,
            "grippers": {a: float(state[f"{a}_gripper"]) for a in ARMS},
            "receiver_tcp": list(map(float, state[self.receiver + "_tcp_pose"][:3])),
            "joints": list(map(float, state["arm_qpos_real12"])),
            "errors": errors,
            "aligned": bool(
                errors
                and errors["radial_m"] <= 0.008
                and min(errors["alignment"], errors["vertical"])
                >= math.cos(math.radians(10))
            ),
        }

    def observation(self) -> dict:
        """Supply the native three RGB views and full RPent robot state to LingBot."""
        return {"views": self.views, "robot_state": self.info["robot_state"]}

    def blocked(self) -> dict:
        """Screen approach and closure poses using native cuRobo without stepping physics."""
        from robotwin.envs.utils.action import ArmTag

        denied = {}
        arm = ArmTag(self.donor)
        old = self.task.plan_success
        try:
            for band in BANDS[OBJECTS[self.name]]:
                self.task.plan_success = True
                if self.name == MIC:
                    if math.dist(*self.state["anchors"].values()) < 0.005:
                        denied[band] = "ambiguous_contact_anchors"
                        continue
                    _, actions = self.task.grasp_actor(
                        self.actor,
                        arm_tag=arm,
                        contact_point_id=self.zones[band],
                        pre_grasp_dis=0.10,
                    )
                else:
                    _, actions = grasp(self.task, arm, band, self.zones)
                poses = [a.target_pose for a in actions if a.action == "move"]
                if not poses or any(target is None for target in poses):
                    denied[band] = "no_grasp_pose"
                    continue
                for target in poses:
                    plan = self.facade.plan_arm_path(self.donor, target)
                    if (
                        plan["status"] != "Success"
                        or plan["position"] is None
                        or not len(plan["position"])
                    ):
                        denied[band] = "no_collision_free_path"
                        break
        finally:
            self.task.plan_success = old
        return denied

    def step(self, action: list) -> None:
        """Advance exactly one predicted EEF16 waypoint and sample physical feedback."""
        _, _, done, cut, self.info = self.facade.step(action, action_type="ee")
        status = self.info["episode_status"]
        self.count = int(status["take_action_cnt"])
        self.native = bool(status["eval_success"])
        self.done = bool(done or cut or self.native)
        self.state = self._observe()
        self.success = self.native
        if self.name == INSERT:
            self.success = bool(
                self.native
                and self.state["aligned"]
                and self.state["errors"]["height_m"] <= 0.005
            )
        self._frame()


@contextmanager
def connect(spec: dict, root: Path) -> Iterator[tuple]:
    """Create a private simulator, validate the borrowed model and release the simulator."""
    from rpent.utils.config import get_rlinf_repo_path

    sys.path.insert(0, str(get_rlinf_repo_path()))
    from robotwin.assets import validate_root

    from components.models.lingbot.client import LingBotVLAClient
    from components.models.lingbot.contracts import vla_runtime_contract
    from components.sim.robotwin.contracts import env_runtime_contract
    from components.sim.robotwin.env_server import RoboTwinEnvFacade, make_env

    host, port = spec["endpoint"].rsplit(":", 1)
    model = LingBotVLAClient(host=host, port=int(port))
    model.validate_contract(vla_runtime_contract())
    native = BLOCK if spec["task"] == INSERT else spec["task"]
    config = "demo_clean" if spec["split"] == "train" else "demo_randomized"
    assets = validate_root(os.environ["ROBOTWIN_ASSETS_PATH"])
    # RoboTwin seeds NumPy and torch, but some scene choices use Python's RNG.
    random.seed(spec["seed"])
    args = {
        "task_name": native,
        "task_config": config,
        "seed": spec["seed"],
        "max_episode_steps": 10000,
    }
    env = make_env(assets_path=str(assets["root"]), **args)
    facade = RoboTwinEnvFacade(env, metadata=env_runtime_contract(**args))
    try:
        _, info = facade.reset()
        if (
            info["episode_status"]["take_action_cnt"]
            or info["episode_status"]["actual_seed"] != spec["seed"]
        ):
            raise RuntimeError("Expected a clean matched reset")
        world = World(facade, spec, info, root)
        try:
            yield world, model, assets["revision"]
        finally:
            world.video.release()
    finally:
        facade.close()


def qwen(obs: dict, stage: str, contract: str, plan: dict) -> str:
    """Optionally request one visual subgoal using a bounded tool call to DashScope."""
    import cv2
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout=60.0,
        max_retries=0,
    )
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(obs["views"]["head"]["rgb"], cv2.COLOR_RGB2BGR)
    )
    if not ok:
        raise RuntimeError("Failed to encode the current head view")
    image = base64.b64encode(buf).decode()
    text = json.dumps(
        {
            "current_step": stage,
            "required": contract,
            "path": plan.get("path", []),
            "requested": plan["receiver"],
            "donor": plan["donor"],
        }
    )
    reply = client.chat.completions.create(
        model="qwen3.8-flash",
        max_tokens=256,
        messages=[
            {
                "role": "system",
                "content": "Call execute_vla once. Give a short English motion cue for this visible scene. Keep the assigned hands, regions and stage.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + image},
                    },
                ],
            },
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "execute_vla",
                    "parameters": {
                        "type": "object",
                        "properties": {"cue": {"type": "string"}},
                        "required": ["cue"],
                    },
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "execute_vla"}},
    )
    calls = reply.choices[0].message.tool_calls
    if not calls or len(calls) != 1 or calls[0].function.name != "execute_vla":
        raise ValueError("Expected exactly one execute_vla call from Qwen")
    cue = json.loads(calls[0].function.arguments)["cue"]
    if not isinstance(cue, str) or not cue.strip() or len(cue) > 400:
        raise ValueError("Invalid motion cue from Qwen")
    return f"{contract} {cue.strip()}"
