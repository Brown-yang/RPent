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

"""Coordinate two logical gripper roles through graph queries and a shared VLA."""

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

from taskgraph.p1.graph import BANDS, INSERT, MIC, OBJECTS, RECEIVERS, STACK, query


def log(path: Path, event: dict) -> None:
    """Flush a decision before the corresponding policy call or action."""
    with path.open("a") as stream:
        stream.write(json.dumps(event, allow_nan=False) + "\n")


def request(task: str, state: dict, receiver: str | None) -> dict:
    """Have the receiving role reserve a region before the donor starts closing."""
    if task == STACK:
        return {"receiver": None, "source": "not_applicable"}
    bands = RECEIVERS[OBJECTS[task]]
    if receiver is not None:
        if receiver not in bands:
            raise ValueError("Invalid external receiver region")
        return {"receiver": receiver, "source": "external"}
    # A geometric prediction at reset cannot consult future contacts or labels.
    costs = {k: math.dist(state["receiver_tcp"], state["anchors"][k]) for k in bands}
    return {
        "receiver": min(costs, key=costs.get),
        "source": "predicted",
        "distance_m": costs,
    }


def guide(raw: list, anchors: dict, side: str, band: str) -> list:
    """Bound the VLA translation residual along the contact axis during approach."""
    result = list(map(float, raw))
    j = {"left": 0, "right": 8}[side]
    if result[j + 7] <= 0.5:
        return result
    first, last = list(anchors.values())[0], list(anchors.values())[-1]
    axis = [b - a for a, b in zip(first, last)]
    norm = math.hypot(*axis)
    if norm < 0.005:
        return result
    axis = [x / norm for x in axis]
    quat = result[j + 3 : j + 7]
    scale = math.hypot(*quat)
    if scale < 1e-6:
        raise ValueError("Degenerate EEF orientation")
    w, x, y, z = (v / scale for v in quat)
    # RoboTwin's gripper center is 120 mm along the local EEF x direction.
    direction = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    tcp = [result[j + i] + 0.12 * direction[i] for i in range(3)]
    diff = [a - b for a, b in zip(anchors[band], tcp)]
    along = sum(a * b for a, b in zip(diff, axis))
    radial = math.hypot(*(x - along * u for x, u in zip(diff, axis)))
    if radial < 0.10 and abs(along) < 0.18:
        residual = max(-0.025, min(0.025, along)) * (1 - radial / 0.10)
        for i in range(3):
            result[j + i] += residual * axis[i]
    return result


def _instruction(task, native, stage, donor, receiver, plan, state):
    if not plan["donor"]:
        return native
    d, r = plan["donor"], plan["receiver"]

    def describe(band):
        if task != MIC:
            return {"middle": "middle", "low": "lower end", "high": "upper end"}[band]
        position = state["anchors"][band]
        return (
            f"grip region {band} near xyz {tuple(round(p, 3) for p in position)} metres"
        )

    actions = {
        "grasp": f"Use the {donor} gripper to grasp the {describe(d)}. Leave the {describe(r)} free for the {receiver} gripper.",
        "handoff": f"Keep holding with the {donor} gripper until the {receiver} gripper grasps the {describe(r)}. Then release the {donor} gripper.",
        "regrip": f"Keep the {donor} gripper closed. Open only the {receiver} gripper and reposition it at the {describe(r)}.",
        "recover": f"Safely set the object down if lifted, open the {donor} gripper and retreat for a new grasp.",
        "place": f"Use the {receiver} gripper to place the block on the blue pad and release.",
        "align": f"Align the free lower end over the square socket with the {receiver} gripper.",
        "insert": f"Lower the aligned end into the socket, then release with the {receiver} gripper.",
        "finish": f"Lift with the {receiver} gripper while keeping the {donor} gripper open.",
    }
    return f"{native} Current step: {actions[stage]}"


class Coordinator:
    """Track contact transitions, bounded recovery and ownership of the shared policy."""

    def __init__(self, db: sqlite3.Connection, spec: dict, world: Any, root: Path):
        self.db = db
        self.spec = spec
        self.world = world
        self.root = root
        self.task = spec["task"]
        self.donor = world.donor
        self.receiver = "left" if self.donor == "right" else "right"
        self.msg = request(self.task, world.state, spec["receiver"])
        self.initial_z = world.state["pose"][2]
        self.stage = "stack" if self.task == STACK else "grasp"
        self.retries = 0
        self.closed_frames = 0
        self.first_close = None
        self.first_window_ended = False
        self.receiver_errors = 0
        self.measured = None
        self.held = None
        self.received = None
        self.first_failure = None
        self.grasp = False
        self.handoff = False
        self.hold_count = 0
        self.first_request = None
        self.fallback = False
        self.query_seconds = 0.0
        self.decide()

    def record(self, event: str, **payload: Any) -> None:
        """Append a replayable decision with the number of actions already executed."""
        log(
            self.root / "decisions.jsonl",
            {
                "event": event,
                "action": self.world.count,
                "stage": self.stage,
                **payload,
            },
        )

    def decide(self) -> None:
        """Consume a reserved-region message and request a feasible complementary grasp."""
        start = time.monotonic()
        method = self.spec["method"]
        r = self.msg["receiver"]
        if method == "forced":
            self.plan = {
                "donor": self.spec["donor"],
                "receiver": r,
                "method": method,
                "reason": "training_assignment",
            }
        else:
            blocked = (
                self.world.blocked()
                if method != "native" and self.task != STACK
                else {}
            )
            self.plan = query(
                self.db,
                self.task,
                r,
                method=method,
                blocked=blocked,
                minimum=self.spec["minimum"],
                allow_rebind=self.msg["source"] == "predicted",
            )
            self.plan["blocked"] = blocked
        elapsed = time.monotonic() - start
        self.query_seconds += elapsed
        if not self.retries:
            self.first_request = self.plan["donor"]
            self.abstention = (
                self.plan["reason"] if self.first_request is None else None
            )
        decision = {
            "action": self.world.count,
            "donor_arm": self.donor,
            "receiver_arm": self.receiver,
            "message": self.msg,
            "plan": self.plan,
            "seconds": elapsed,
            "retry": self.retries,
        }
        log(self.root / "queries.jsonl", decision)
        self.record("query", **{k: v for k, v in decision.items() if k != "action"})

    def command(self) -> tuple[str, str]:
        """Bind the plan to a stage instruction and the role responsible for it."""
        role = {
            "grasp": self.donor,
            "handoff": "both",
            "recover": self.donor,
            "stack": "both",
        }.get(self.stage, self.receiver)
        owner = self.plan.get("roles", {}).get(self.stage)
        if owner:
            role = {"donor": self.donor, "receiver": self.receiver, "both": "both"}.get(
                owner, role
            )
        if self.fallback or not self.plan["donor"]:
            return "both", self.world.instruction
        return role, _instruction(
            self.task,
            self.world.instruction,
            self.stage,
            self.donor,
            self.receiver,
            self.plan,
            self.world.state,
        )

    def control(self, raw: list) -> list:
        """Apply the same optional spatial interface to all non-native methods."""
        if self.spec["control"] == "axis" and self.plan["donor"] and not self.fallback:
            if self.stage == "grasp":
                return guide(
                    raw, self.world.state["anchors"], self.donor, self.plan["donor"]
                )
            if self.stage == "handoff":
                return guide(
                    raw,
                    self.world.state["anchors"],
                    self.receiver,
                    self.plan["receiver"],
                )
        return list(map(float, raw))

    def _advance(self, default):
        steps = self.plan.get("steps", [])
        if self.stage in steps:
            i = steps.index(self.stage) + 1
            return steps[i] if i < len(steps) else "finish"
        return default

    def _error(self, reason, correction="recover"):
        if not self.first_failure:
            self.first_failure = {
                "stage": self.stage,
                "reason": reason,
                "action": self.world.count,
            }
        self.record("deviation", reason=reason)
        if self.retries < self.spec["retries"] and self.spec["method"] != "forced":
            self.retries += 1
            self.stage = correction
            self.record("replan", reason=reason)
        else:
            self.fallback = True
            self.record("fallback", reason="retry_limit")

    def feedback(self) -> bool:
        """Replan on persistent contact errors. Return true to discard stale predictions."""
        if self.task == STACK:
            return False
        s = self.world.state
        donor, other = s["contacts"][self.donor], s["contacts"][self.receiver]
        aperture = s["grippers"][self.donor]
        closed = aperture <= 0.5
        lifted = s["pose"][2] > self.initial_z + 0.025
        valid = BANDS[OBJECTS[self.task]]
        before = self.stage
        if self.first_close is not None and not closed:
            self.first_window_ended = True
        if self.stage == "recover":
            if aperture > 0.8 and not lifted:
                self.stage = "grasp"
                self.closed_frames = self.hold_count = 0
                self.decide()
            return self.stage != before
        if self.stage == "grasp":
            self.closed_frames = self.closed_frames + 1 if closed else 0
            if closed and self.first_close is None:
                self.first_close = self.world.count
                self.record("first_close", measured=donor)
            if (
                closed
                and donor in valid
                and self.measured is None
                and not self.first_window_ended
            ):
                self.measured = donor
            self.hold_count = (
                self.hold_count + 1 if closed and donor in valid and lifted else 0
            )
            mismatch = donor in valid and donor != self.plan["donor"]
            miss = donor == "none" and aperture <= 0.2
            if (
                self.plan["donor"]
                and not self.fallback
                and self.closed_frames >= 2
                and (mismatch or miss)
                and other not in valid
            ):
                self._error("wrong_band" if mismatch else "empty_close")
                return True
            if self.hold_count >= 2:
                self.grasp = True
                self.held = donor
                self.stage = self._advance("handoff")
                self.record("donor_holds", measured=donor)
        if self.stage == "regrip":
            if s["grippers"][self.receiver] > 0.8 or not closed or not lifted:
                self.stage = "handoff"
                self.record("recheck_receiver")
            else:
                return False
        if self.stage == "handoff":
            mismatch = (
                self.plan["donor"]
                and not self.fallback
                and lifted
                and closed
                and donor in valid
                and s["grippers"][self.receiver] <= 0.5
                and other in valid
                and other != self.plan["receiver"]
            )
            self.receiver_errors = self.receiver_errors + 1 if mismatch else 0
            if self.receiver_errors >= 2:
                self.receiver_errors = 0
                self._error("wrong_receiver_band", "regrip")
                return True
            if (
                other in valid
                and s["grippers"][self.receiver] <= 0.5
                and aperture > 0.8
                and lifted
            ):
                self.handoff = True
                self.received = other
                self.stage = self._advance(
                    {MIC: "finish", INSERT: "align"}.get(self.task, "place")
                )
                self.record(
                    "receiver_holds", measured=other, requested=self.plan["receiver"]
                )
            elif (
                not lifted
                and donor == "none"
                and other == "none"
                and not self.fallback
                and self.plan["donor"]
            ):
                self._error("dropped")
                return True
        if self.stage == "align" and s["aligned"]:
            self.stage = self._advance("insert")
            self.record("aligned")
        return before != self.stage


def execute(
    db: sqlite3.Connection,
    spec: dict,
    world: Any,
    model: Any,
    root: Path,
    planner: Any = None,
) -> dict:
    """Run receding-horizon LingBot control. Only the simulator supplies success."""
    import numpy as np

    start = time.monotonic()
    agent = Coordinator(db, spec, world, root)
    calls = adjusted = 0
    log(
        root / "events.jsonl",
        {"frame": 0, "action": 0, "stage": "reset", **world.state},
    )
    while not world.done and world.count < spec["max_actions"]:
        role, instruction = agent.command()
        obs = world.observation()
        if planner and agent.plan["donor"] and not agent.fallback:
            instruction = planner(obs, agent.stage, instruction, agent.plan)
        obs["task_language"] = instruction
        calls += 1
        agent.record(
            "call_lingbot",
            call=calls,
            role=role,
            instruction=instruction,
            donor=agent.plan["donor"],
            receiver=agent.plan["receiver"],
        )
        raw = np.asarray(model.infer(obs), dtype=float)
        if (
            raw.ndim != 2
            or raw.shape[1] != 16
            or not len(raw)
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected a nonempty finite LingBot [N,16] chunk")
        for predicted in raw[: min(spec["horizon"], spec["max_actions"] - world.count)]:
            action = agent.control(predicted)
            changed = action != predicted.tolist()
            adjusted += int(changed)
            expected = world.count + 1
            world.step(action)
            if world.count != expected:
                raise RuntimeError("RoboTwin did not execute exactly one native action")
            log(
                root / "events.jsonl",
                {
                    "frame": world.count,
                    "action": world.count,
                    "stage": agent.stage,
                    "call": calls,
                    "role": role,
                    "source": "vla_axis" if changed else "vla",
                    "prediction": predicted.tolist(),
                    "executed": action,
                    **world.state,
                },
            )
            if agent.feedback() or world.done:
                break
    goal = bool(world.success)
    if not goal and not agent.first_failure:
        agent.first_failure = {
            "stage": agent.stage,
            "action": world.count,
            "reason": "native_stop" if world.done else "action_limit",
        }
    agent.record(
        "stop", goal=goal, native=world.native, first_failure=agent.first_failure
    )
    return {
        "goal": goal,
        "native": world.native,
        "grasp": agent.grasp,
        "handoff": agent.handoff,
        "first_failure": agent.first_failure,
        "first_close": agent.first_close,
        "measured": agent.measured,
        "held": agent.held,
        "received": agent.received,
        "abstention": agent.abstention,
        "bound_receiver": agent.plan["receiver"],
        "recommended": agent.first_request,
        "receiver_request": agent.msg,
        "query_seconds": agent.query_seconds,
        "actions": world.count,
        "frames": world.count + 1,
        "vla_calls": calls,
        "adjusted": adjusted,
        "retries": agent.retries,
        "seconds": time.monotonic() - start,
        "stop": "success" if goal else "native_stop" if world.done else "action_limit",
    }
