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


"""Frozen P0 development design, pairing checks and scene-level diagnostics."""

import csv
import itertools
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from taskgraph.p0.evidence import BANDS

CONDITIONS = {
    "contact": ("open",),
    "passage": ("left", "right"),
    "insertion": ("aligned", "rotated"),
}
ARMS = ("base", "graph_text", "geometry_direct", "graph_direct")
RECEIVER = "low"
GEOMETRY = {"low": "high", "high": "low"}


def design(suite: str, scenes: int) -> list[dict]:
    """Freeze the order, reset and nuisance offsets before inspecting outcomes."""
    if suite not in (*CONDITIONS, "all") or not 1 <= scenes <= 12:
        raise ValueError("Expected a P0 script suite and 1 to 12 development layouts")
    rows = []
    for seed in range(240000, 240000 + scenes):
        for name, conditions in CONDITIONS.items():
            if suite not in ("all", name):
                continue
            contact = name == "contact"
            cells = list(
                itertools.product(
                    conditions,
                    ("low", "high") if contact else BANDS,
                    range(1 if contact else 2),
                )
            )
            random.Random(f"p0-v1:{name}:{seed}").shuffle(cells)
            for order, (condition, donor, repeat) in enumerate(cells):
                rows.append(
                    {
                        "id": f"{name}_{seed}_{condition}_{donor}_{repeat}",
                        "suite": name,
                        "seed": seed,
                        "condition": condition,
                        "repeat": repeat,
                        "order": order,
                        "receiver": RECEIVER,
                        "recommended": None,
                        "commanded": donor,
                        "offset_mm": (seed % 5 - 2) if name == "passage" else 0,
                    }
                )
    return rows


def online_design(seed: int, receiver: str, rule: dict) -> list[dict]:
    """Compare the same frozen graph choice through text and through a physical prefix."""
    if seed not in range(100001, 100006) or receiver not in GEOMETRY:
        raise ValueError(
            "Expected an official handover_block seed and a low/high request"
        )
    choice = rule[receiver]
    if choice not in GEOMETRY:
        raise ValueError("Graph did not return a supported contact band")
    arms = list(ARMS)
    random.Random(f"p0-v1:{seed}:{receiver}").shuffle(arms)
    rows = []
    for order, arm in enumerate(arms):
        rec = {"base": None, "geometry_direct": GEOMETRY[receiver]}.get(arm, choice)
        rows.append(
            {
                "id": f"online_{seed}_{receiver}_{arm}",
                "suite": "online",
                "seed": seed,
                "arm": arm,
                "order": order,
                "receiver": receiver,
                "recommended": rec,
                "commanded": rec if arm.endswith("_direct") else None,
            }
        )
    return rows


def save_json(path: Path, data: dict) -> None:
    """Publish a result only after serializing every field successfully."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a complete, non-empty table with a deterministic header."""
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate(rows: list[dict], expected: list[dict]) -> None:
    """Reject extra, missing, stale or unmatched trials before computing averages."""
    if (
        not expected
        or len({r["id"] for r in rows}) != len(rows)
        or Counter(r["id"] for r in rows) != Counter(r["id"] for r in expected)
    ):
        raise ValueError("Expected exactly one result per design row")
    by_id = {r["id"]: r for r in rows}
    pairs = defaultdict(set)
    versions = set()
    for spec in expected:
        row = by_id[spec["id"]]
        if any(row[k] != v for k, v in spec.items()):
            raise ValueError(f"Trial does not match plan: {spec['id']}")
        if not row["init_hash"] or not row["asset_revision"] or row["frames"] < 1:
            raise ValueError(f"Missing reset or frame evidence: {spec['id']}")
        pairs[row["seed"]].add(row["init_hash"])
        versions.add((row["asset_revision"], row["version"]))
        if row["suite"] == "online":
            if row["native"] is not None and type(row["native"]) is not bool:
                raise ValueError("Invalid native outcome")
        else:
            stages = [row[k] for k in ("grasp", "handoff", "goal")]
            if any(type(x) is not bool for x in stages) or stages != sorted(
                stages, reverse=True
            ):
                raise ValueError(f"Invalid stages: {spec['id']}")
    if any(len(group) != 1 for group in pairs.values()) or len(versions) != 1:
        raise ValueError("Mismatched initial states, versions or assets")


def headroom(rows: list[dict]) -> tuple[list[dict], dict]:
    """Compute paired repeat means and strict reversals, retaining ties and all failures."""
    suite = rows[0]["suite"]
    if suite not in ("passage", "insertion"):
        raise ValueError("Headroom needs passage or insertion trials")
    seeds = sorted({r["seed"] for r in rows})
    validate(rows, design(suite, len(seeds)))
    cells = {
        (r["seed"], r["condition"], r["commanded"], r["repeat"]): int(r["goal"])
        for r in rows
    }
    out = []
    reversals = eligible = disjoint = 0
    for seed in seeds:
        winners = []
        for condition in CONDITIONS[suite]:
            repeats = {d: [cells[seed, condition, d, i] for i in (0, 1)] for d in BANDS}
            rates = {d: statistics.mean(vals) for d, vals in repeats.items()}
            best = max(rates.values())
            chosen = {d for d in BANDS if rates[d] == best}
            winners.append(chosen)
            fixed = GEOMETRY[RECEIVER]
            out.append(
                dict(
                    seed=seed,
                    condition=condition,
                    receiver=RECEIVER,
                    **rates,
                    winners="|".join(sorted(chosen)),
                    tie=len(chosen) > 1,
                    best=best,
                    rule=fixed,
                    fixed=rates[fixed],
                    gap=best - rates[fixed],
                    repeat_agreement=statistics.mean(
                        x == y for x, y in repeats.values()
                    ),
                )
            )
        a, b = winners
        disjoint += int(a.isdisjoint(b))
        if len(a) == len(b) == 1:
            eligible += 1
            reversals += int(a != b)
    gap = statistics.mean(r["gap"] for r in out)
    return out, {
        "scenes": len(seeds),
        "trials": len(rows),
        "requests": len(out),
        "mean_gap": gap,
        "ties": sum(r["tie"] for r in out),
        "unique_pairs": eligible,
        "reversals": reversals,
        "reversal_rate": reversals / eligible if eligible else None,
        "disjoint_winner_rate": disjoint / len(seeds),
        "repeat_agreement": statistics.mean(r["repeat_agreement"] for r in out),
        "revisit_design": gap == 0,
    }


def measurements(r: dict) -> dict:
    """Flatten event references without interpreting unknown values as misses."""
    result = {
        k: r[k]
        for k in (
            "id",
            "seed",
            "receiver",
            "recommended",
            "commanded",
            "accepted",
            "init_hash",
            "asset_revision",
            "frames",
            "actions",
            "native",
        )
    }
    for arm in ("left", "right"):
        data = r[arm]
        result[arm + "_measured"] = data["measured"]
        result[arm + "_missing"] = data["missing"]
        for event in ("first_close", "first_contact", "stable_hold"):
            ref = data[event] or {}
            for key in ("frame", "action"):
                result[f"{arm}_{event}_{key}"] = ref.get(key)
    failure = r["first_failure"] or {}
    result.update(
        {"failure_" + k: failure.get(k) for k in ("reason", "stage", "frame", "action")}
    )
    target = r["commanded"] or r["recommended"]
    band = r.get("prefix_left", r["left"])["measured"]
    result["treatment_measured"] = band
    result["hit"] = None if target is None or band == "unknown" else band == target
    if r["commanded"] and not r["accepted"] and result["hit"] is True:
        result["hit"] = False
    return result


def report(root: Path, expected: list[dict]) -> dict:
    """Summarize validated raw records. Keep the insertion and passage studies separate."""
    rows = [json.loads((root / r["id"] / "trial.json").read_text()) for r in expected]
    validate(rows, expected)
    write_csv(
        root / "episodes.csv",
        [
            {
                **measurements(r),
                **{
                    k: r[k]
                    for k in (
                        "suite",
                        "condition",
                        "repeat",
                        "order",
                        "seconds",
                        "grasp",
                        "handoff",
                        "constraint",
                        "goal",
                    )
                },
            }
            for r in rows
        ],
    )
    result = {}
    for suite in CONDITIONS:
        selected = [r for r in rows if r["suite"] == suite]
        if not selected:
            continue
        table = [
            {
                **measurements(r),
                **{
                    k: r[k]
                    for k in (
                        "condition",
                        "repeat",
                        "order",
                        "offset_mm",
                        "grasp",
                        "handoff",
                        "constraint",
                        "goal",
                    )
                },
            }
            for r in selected
        ]
        if suite == "contact":
            write_csv(root / "contact_matrix.csv", table)
            counts = {
                d: Counter(r["left_measured"] for r in table if r["commanded"] == d)
                for d in ("low", "high")
            }
            result[suite] = {
                "trials": len(selected),
                "counts": counts,
                "accepted": sum(r["accepted"] is True for r in table),
                "hits": sum(r["hit"] is True for r in table),
                "unknown": sum(r["hit"] is None for r in table),
                "hit_rate_all": statistics.mean(r["hit"] is True for r in table),
                "hit_rate_observed": statistics.mean(
                    r["hit"] for r in table if r["hit"] is not None
                )
                if any(r["hit"] is not None for r in table)
                else None,
                "revisit_control": counts["low"] == counts["high"]
                or any(not counts[d][d] for d in counts),
            }
        else:
            stats, result[suite] = headroom(selected)
            prefix = "insertion_" if suite == "insertion" else ""
            write_csv(root / f"{prefix}candidate_trials.csv", table)
            write_csv(root / f"{prefix}headroom.csv", stats)
    save_json(
        root
        / ("summary.json" if len(result) > 1 else f"{next(iter(result))}_summary.json"),
        result,
    )
    return result
