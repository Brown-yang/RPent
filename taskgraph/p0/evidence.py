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


"""Measure physical contacts independently of any planner or controller label."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from taskgraph.handover import _state

ARMS = ("left", "right")
BANDS = ("low", "middle", "high")


def local_point(pose: list, point: list) -> list[float]:
    """Transform a world contact into the long block's xyz frame (SAPIEN wxyz)."""
    if (
        len(pose) != 7
        or len(point) != 3
        or not all(map(math.isfinite, [*pose, *point]))
    ):
        raise ValueError("Expected a finite xyz/wxyz pose and a finite xyz contact")
    norm = math.hypot(*pose[3:])
    if norm < 1e-8:
        raise ValueError("Invalid block quaternion")
    w, x, y, z = (v / norm for v in pose[3:])
    a, b, c = (p - o for p, o in zip(point, pose))
    return [
        (1 - 2 * (y * y + z * z)) * a
        + 2 * (x * y + w * z) * b
        + 2 * (x * z - w * y) * c,
        2 * (x * y - w * z) * a
        + (1 - 2 * (x * x + z * z)) * b
        + 2 * (y * z + w * x) * c,
        2 * (x * z + w * y) * a
        + 2 * (y * z - w * x) * b
        + (1 - 2 * (x * x + y * y)) * c,
    ]


def region(points: list | None) -> str:
    """Classify all local z contacts by nearest anchor at -70, 0 or +70 mm."""
    if points is None:
        return "unknown"
    if not points:
        return "none"
    bands = set()
    for _, _, z in points:
        if not math.isfinite(z):
            return "unknown"
        if abs(abs(z) - 0.035) <= 1e-6:
            return "boundary"
        bands.add("low" if z < -0.035 else "high" if z > 0.035 else "middle")
    return next(iter(bands)) if len(bands) == 1 else "boundary"


def fingerprint(state: dict) -> str:
    """Use the same five-decimal reset fingerprint as the historical 2x2."""
    reset = {k: [round(x, 5) for x in v] for k, v in state.items()}
    return hashlib.sha256(json.dumps(reset, sort_keys=True).encode()).hexdigest()


def contacts(scene: Any, links: dict, pose: list) -> dict:
    """Read gripper–box manifolds. Discard positive-separation speculative points."""
    local = {arm: [] for arm in ARMS}
    manifolds = scene.get_contacts()
    if manifolds is None:
        return dict.fromkeys(ARMS)
    for contact in manifolds:
        names = [body.entity.name for body in contact.bodies]
        if "box" not in names:
            continue
        names.remove("box")
        for arm in ARMS:
            if names[0] not in links[arm] or local[arm] is None:
                continue
            for point in contact.points:
                if not math.isfinite(point.separation) or point.position is None:
                    local[arm] = None
                    break
                if point.separation > 0:
                    continue
                try:
                    local[arm].append(
                        local_point(pose, list(map(float, point.position)))
                    )
                except ValueError:
                    local[arm] = None
                    break
    return local


class Attempt:
    """Track only the first close-to-open window so retries cannot overwrite a miss."""

    def __init__(self, floor: float):
        self.floor = floor
        self.armed = False
        self.ended = False
        self.closed = None
        self.first_touch = None
        self.hold = None
        self.missing = False
        self.raised = []

    def sample(self, marker: dict, aperture: float, xyz: list, band: str) -> None:
        """Mark closure from the drive command, and hold from raised physical contact."""
        if self.ended:
            return
        if aperture > 0.5:
            self.raised.clear()
            self.armed = True
            if self.closed and aperture > 0.8:
                self.ended = True
            return
        if not self.armed:
            return
        if not self.closed:
            self.closed = marker
        if band == "unknown":
            self.missing = True
        if band in ("unknown", "none"):
            self.raised.clear()
            return
        hit = dict(marker, region=band)
        if not self.first_touch:
            self.first_touch = hit
        if xyz[2] <= self.floor + 0.025:
            self.raised.clear()
            return
        self.raised = (self.raised + [xyz])[-3:]
        if (
            not self.hold
            and len(self.raised) == 3
            and max(math.dist(p, xyz) for p in self.raised) < 0.003
        ):
            self.hold = hit

    def result(self) -> dict:
        """Keep missing observations separate from confirmed empty contact windows."""
        hit = self.hold or self.first_touch
        measured = (
            hit["region"]
            if hit
            else ("unknown" if self.missing or not self.closed else "none")
        )
        return {
            "first_close": self.closed,
            "first_contact": self.first_touch,
            "stable_hold": self.hold,
            "measured": measured,
            "missing": self.missing,
        }


class Trace:
    """Write an append-only stream, with matching action and frame IDs in both modes."""

    def __init__(self, task: Any, path: Path, row: dict):
        self.task = task
        self.path = path
        self.initial = _state(task)
        self.frame = -1
        self.action = 0
        self.stage = "reset"
        self.attempts = {arm: Attempt(self.initial["box"][2]) for arm in ARMS}
        self.links = {}
        fixed = {
            arm: set(getattr(task.robot, arm + "_fix_gripper_name")) for arm in ARMS
        }
        shared = fixed["left"] & fixed["right"]
        for arm in ARMS:
            joints = getattr(task.robot, arm + "_gripper")
            self.links[arm] = {joint.child_link.get_name() for joint, _, _ in joints}
            # ALOHA can supply one shared fixed-link list to both arms.
            self.links[arm].update(fixed[arm] - shared)
            if not self.links[arm]:
                raise ValueError(f"No unambiguous gripper links for {arm}")
        if self.links["left"] & self.links["right"]:
            raise ValueError("Ambiguous gripper link names across arms")
        self.info = {
            "initial": self.initial,
            "init_hash": fingerprint(self.initial),
            "accepted": None,
            "first_failure": None,
        }
        self.emit(
            "reset",
            trial=row,
            shared_fixed_links=sorted(shared),
            **self.info,
            links={a: sorted(s) for a, s in self.links.items()},
        )

    def emit(self, event: str, **data: Any) -> None:
        """Flush complete JSON lines so a killed environment still leaves usable evidence."""
        with self.path.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        event=event,
                        frame=self.frame,
                        action=self.action,
                        stage=self.stage,
                        **data,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )

    def capture(self, **metadata: Any) -> None:
        """Sample one frame of poses, gripper drive values and local contacts."""
        self.frame += 1
        state = _state(self.task)
        points = contacts(self.task.scene, self.links, state["box"])
        bands = {a: region(points[a]) for a in ARMS}
        marker = {"frame": self.frame, "action": self.action, "stage": self.stage}
        self.emit("frame", state=state, local_xyz=points, bands=bands, **metadata)
        for arm in ARMS:
            attempt = self.attempts[arm]
            attempt.sample(marker, state[arm][-1], state["box"][:3], bands[arm])
            for event, ref in (
                ("first_close", attempt.closed),
                ("first_contact", attempt.first_touch),
                ("stable_hold", attempt.hold),
            ):
                if ref and ref["frame"] == self.frame:
                    self.emit(event, arm=arm, region=bands[arm])

    def fail(self, reason: str) -> None:
        """Preserve the earliest diagnosed failure, even if the planner recovers."""
        if not self.info["first_failure"]:
            self.info["first_failure"] = {
                "frame": self.frame,
                "action": self.action,
                "stage": self.stage,
                "reason": reason,
            }
            self.emit("failure", reason=reason)

    def summary(self) -> dict:
        """Return the physical measurements and their provenance."""
        return {
            **self.info,
            "frames": self.frame + 1,
            "actions": self.action,
            **{a: x.result() for a, x in self.attempts.items()},
        }
