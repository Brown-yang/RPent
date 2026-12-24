# TaskGraph Research Plan and Reproduction Checklist

[中文](README.md) · [Experiment checklist](checklist.csv) · [Published results and runtime](../results/README.md) · [Setup](../README.md)

**Question**　An object admits several stable grasps. Can a robot use experience to anticipate the needs of a later handoff, alignment or assembly step, then complete a sequence of skills it has never seen together?

## First Server Session With Codex

> Read the root `AGENTS.md` and this protocol in your `taskgraph` checkout. Run R0 and implement P0-01 following `checklist.csv`. On a simulation host, replay R1, then implement and verify P0-02. Start with one complete matched scene. Compare video, physical contacts and stage events. Preserve the historical data and both `base` and `graph` paths. Report the commit, changes, test commands, counts, outputs, failures and next runnable item. List missing resources and continue independent CPU work. Leave paid batches and hardware for later sessions.

The checklist marks existing commands as `available`, historical online replay as `optional` and future work as `planned` or `optional_future`. The `depends_on` column separates prerequisites with `|`. The `artifact` column suggests filenames for evidence. Copy the checklist to the run directory. Keep `state` intact and update `status` (`todo / running / blocked / done`) and `evidence_path` in the copy. Close an item once its evidence is complete. Retain negative results.

## R0–R2 Reproduce the Reference Results

**R0, offline.** Use Bash and Python 3.11 or 3.12 at the repository root. This check reads local CSVs and uses an in-memory database. It needs no GPU, network or API key. It saves `release.log` and a copy of the checklist in the run directory.

```bash
set -euo pipefail
mkdir -p logs/taskgraph
run_dir=$(mktemp -d logs/taskgraph/r0.XXXXXXXX)
cp taskgraph/experiments/checklist.csv "$run_dir/"
echo "$run_dir"
git rev-parse HEAD | tee "$run_dir/release.log"
python3 -m unittest discover -s tests/unit_tests/tooling -p 'test_taskgraph*.py' -v 2>&1 | tee -a "$run_dir/release.log"
python3 -m taskgraph.run dry --batch | wc -l | tee -a "$run_dir/release.log"
python3 -m taskgraph.handover design --scenes 40 | wc -l | tee -a "$run_dir/release.log"
python3 - <<'PY' | tee -a "$run_dir/release.log"
from taskgraph.online import graph_advice
print(graph_advice())
PY
```

Expect 11 passing tests at this revision. The [three release tests](../../tests/unit_tests/tooling/test_taskgraph_release.py) read the four published tables. The two counts, 15 and 160, are planned commands and scripted branches. The recommendations should pair a low receiver with a high donor and a high receiver with a low donor. Independent checks of action vectors and frames require the original logs and videos.

| Evidence at [3545362250](https://github.com/Brown-yang/RPent/commit/3545362250919e51520ce3d47b93cf462f0f8db5) | Unit | Finding |
|---|---|---|
| Scripted pilot, 210000–210039 | 40 scenes × 4 contact pairs | Same and opposite bands each passed 64/80 lifts. Placements were 0/80 and 64/80, respectively |
| Training, 220000–220005 | 6 scenes, 24 rows | The [selector](../knowledge.py) checks the grasp-to-handoff edge and ranks grasps using training outcomes |
| Held out, 230000–230005 | 24 trials, one choice for each of 12 requests | TaskGraph, a four-cell lookup and the opposite-band rule chose identical trials and placed 8/12. Both donor grasps failed on each of the other 4 requests |
| Online, 100001–100005 | 5 pairs, 10 runs | Each planner succeeded only on 100002, or 1/5. Six of 8 failures were timeouts. Report the 5 earlier runs separately because the budget differed |

The 223 records comprise 208 scripted trials and 15 policy runs. The 12 offline selections reuse held-out trials. Report the pilot separately from training and test because runtime patches differed. The fixed rule reached the observed ceiling. The records leave gains from graph structure, online control and independent agents unproven.

**R1, one simulated scene.** Use a Linux host with RoboTwin, cuRobo, GPU drivers and assets installed. Follow the [reproduction notes](../results/README.md) to check the [runtime patch](../results/runtime.patch) and rendering settings in an isolated environment. The commands create a fresh directory and run four scripted branches.

```bash
set -euo pipefail
source .venv-robotwin/bin/activate
mkdir -p logs/taskgraph
out=$(mktemp -d logs/taskgraph/smoke.XXXXXXXX)
echo "$out"
python -m taskgraph.handover simulate --start 220000 --scenes 1 --out "$out"
python -m taskgraph.handover report --start 220000 --scenes 1 --out "$out"
```

Check `scenes=1`, `branches=4` and a JSON, JSONL and MP4 file per branch. Compare initial fingerprints, asset revisions and frame counts. Keep partial results. Resume with the same `--out` only if the configuration is unchanged. Replaying 220000 still counts as the same training scene.

**R2, optional paid replay.** Start LingBot separately and use fresh directories as in the [online replay instructions](../results/README.md). Run `graph` first on odd seeds and `base` first on even seeds. Pin Qwen, memory, the frozen LingBot policy, the 1200-second planner limit and 16384 tokens per response. Record discrepancies separately.

The [online launcher](../online.py) accepts the five `handover_block` seeds above. Before a `graph` run it reads the 24 archived training rows and adds two rules to the planner prompt. It ignores newly built SQLite databases. The [LingBot tool](../../robots/robotwin/primitives.py) logs optional prompts and forwards the original task instruction to the VLA. Scripted trials use `demo_clean` and online runs use `demo_randomized`. A difference between their scores cannot isolate the advice effect.

## P0 Test Whether Advice Changes Contact

- [ ] **P0-01 Measure contacts.** In the [scripted probes](../handover.py) and online traces, distinguish the requested receiver band, recommendation, controller target and measured contact. Transform contacts into the object frame. Record frame and action indices at closure, stable hold and first failure. Preserve region identities under rotation. Test synthetic poses, absent contact, boundary crossings and missing frames on CPU. Label gripper-center estimates as proxies.
- [ ] **P0-02 Intervene on the grasp.** Force low and high targets on matched resets with a parameterized grasp primitive. Log command acceptance, measured contacts, missed contact and missing measurements separately. If switching commands leaves the contact distribution unchanged, inspect transforms, overrides and timing before scaling up. Label this as hybrid control.
- [ ] **P0-03 Vary downstream constraints.** Fix the receiving band and initial pose. Route the held object through a narrow left or right approach before exchange. Also test orientation-specific insertion after exchange. Offer at least 3 distinct grasp candidates. For the passage test, use 12 development layouts × 2 directions × 3 candidates × 2 repeats, or 144 scripted attempts. Count insertion trials separately. Match resets within each condition and freeze candidates, perturbations and run order. Give the extension its own collector and analysis. Preserve the 2 × 2 checks.
- [ ] **P0-04 Measure headroom.** For each scene and request, subtract the fixed rule's repeat success rate from the best candidate rate. Average over scenes. Report changes in winners, ties and consistency across repeats. If the gap is zero, revisit the design on development data only. Keep failures and zero-gap scenes. Use the hindsight maximum as a diagnostic.
- [ ] **P0-05 Isolate the interface.** Compare the base planner, graph text, direct geometric control and direct graph control on matched scenes. The two direct variants share candidates, controller and fallback. Compare text and direct control with the same recommendation and measure contact accuracy. Check one complete set for timing, native outcomes and cost before scaling. Only the first two conditions run through the existing online launcher.

## P1 Implement and Test Three Hypotheses

| Item | Hypothesis | Implementation and test |
|---|---|---|
| P1-01 Task memory | Downstream requirements and failure stages help reuse experience | Separate tasks, skills, regions, preconditions, effects and trials. Link each record to frames, poses, action sources, results and versions. Ingest training interactions only |
| P1-02 Multiple hops | Later requirements change the preferred grasp | Trace a free insertion end back through alignment, handoff and grasp. Propagate constraints over at least two edges. Reject unreachable or colliding options, then rank by experience. Log paths, support and abstention reasons. Compare with flat lookup and geometric planning on matched inputs |
| P1-03 Closed-loop control | Pre-action guidance and contact verification reduce errors | Query before the first closure and call an execution interface with spatial arguments. Log contacts, corrections, retries and timeouts. Separate predicted and externally supplied receiver targets |

- [ ] **P1-04 Pilot.** Start with `handover_block`, `handover_mic` and `stack_blocks_two` from the [official suite](../../components/sim/robotwin/eval/demo_randomized.json). Consider `beat_block_hammer` and `place_object_stand` for a 3–5 task pilot. Define relevant regions, successor requirements and success criteria for each task. Stacking can test unnecessary advice. `python3 -m taskgraph.run dry --batch` lists only 15 task-seed pairs across the first three tasks. Implement each task interface before expanding. Report custom assembly separately.

## P2 Freeze the Design and Evaluate

- [ ] **P2-01 / P2-02 Splits and scale.** Deduplicate by object instance, starting state, task and skill composition. Separate training, development and test. Finish tuning before locking the evaluation. Plan for 12–20 tasks, 20–50 object types and 1000–5000 training interactions. Start budgeting 30–50 independent test scenes per task and adjust for the paired pilot effect and desired precision. Extend the launcher and validate additional scene seeds separately. Repeats share a scene. Cover pick and place, handoffs, tools, constrained placement, assembly and long sequences.
- [ ] **P2-03 Main comparison.** M0 native VLA, M1 RPent + VLA, M2 fixed rule, M3 flat experience table, M4 vector retrieval, M5 reachability and collision planner, M6 full TaskGraph. M0 and M1 give system references. Match observations, candidates, controllers and budgets across M2–M6. Share training evidence across data-driven methods. Rules and geometric planning need no training. Document unsupported configurations.
- [ ] **P2-04 Ablations.** Remove one factor from M6 at a time. A1 removes task relations, A2 removes physical constraints from ranking, A3 retains successes only, A4 limits inference to one hop, A5 uses text alone, A6 freezes feedback updates. Keep safety checks active in A2. A1 retains the same records to avoid forced abstention. Evaluate A6 in the incremental memory study.
- [ ] **P2-05 Primary test.** Expose grasp, handoff, alignment and insertion separately in training. Hold out the complete handoff-to-assembly sequence. Compare full-task success on unseen compositions for M6 and a strong baseline chosen in advance. Report separate splits for unseen objects, tasks, compositions and environments. Report ties and compute costs.
- [ ] **P2-06 / P2-07 / P2-08 Reuse.** Compare sample efficiency and retrieval latency on nested training sets of 50, 100, 200, 500 and 1000 records. Replay the same training stream for frozen and incremental memory. Save each round's snapshot and keep evaluation read-only. Switch to a second compatible VLA while holding the graph and inputs fixed. Report paired changes within each policy.

**Compute budget.** The [10 historical online runs](../results/policies.csv) averaged 17.56 minutes. At that rate, 15 tasks × 7 methods × 50 scenes give 5250 runs, about 1537 serial hours. Recalculate from pilot timings, concurrency, storage and API costs for each method.

## P3 Hardware, Coordination and Reporting

- [ ] **P3-01 / P3-02 Hardware.** Check calibration, observation errors and repeatable contact first. Choose 3–5 feasible tasks spanning grasping, tool use, constrained placement or assembly. Initially budget 20–30 attempts per method and task. A single arm can test downstream constraints. Bimanual handover needs suitable hardware. Arrange physical trials separately with the lab.
- [ ] **P3-03 Independent agents, optional.** For coordination claims, record each agent's observations, messages, decisions and actions. Compare with centralized control and no communication. Report communication and waiting costs. The released policy controls both arms jointly.
- [ ] **P3-04 Reporting.** Rebuild main results, ablations, generalization, data scaling and timed success and failure examples from logs. Record sources, script versions and denominators for each figure.

### Evidence and Statistics

Use a fresh `logs/taskgraph/<run_id>/` per batch. Save `manifest.json`, a checklist copy, `episodes.csv`, `events.jsonl` and a trajectory-to-video map. These are proposed artifacts for future runs. Existing commands retain their original outputs. Record the commit, environment and patches, task, model and memory versions, split, seed, initial fingerprint, order and budget. Publish sanitized summaries only. Keep secrets, private videos and transcripts in controlled storage.

Index results by `(task, scene_id, request_id, repeat, method)`. Add `candidate_id` for candidate sweeps. Track infrastructure retries with `attempt_id`. Log native outcomes, failure stages, stop reasons, action counts, VLA calls, retries and elapsed time. Record planner `finish` separately. Count planner timeouts after the task starts as failures. Record infrastructure errors separately and replay the affected matched set under a preset policy. Report coverage and fallback outcomes for abstentions.

Report per-task counts and denominators, the task macro-average and paired differences. Bootstrap scenes within tasks for 95% intervals, keeping all methods, requests and repeats together. Also report coverage, contact accuracy, unknown contacts, handoff and recovery rates, retrieval latency and elapsed time. Use every issued target in the contact accuracy denominator and report the measurable subset separately.
