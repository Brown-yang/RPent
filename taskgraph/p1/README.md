# P1 · 任务知识图谱与 LingBot 闭环执行 / Task Graph and LingBot Control

P1 从任务目标倒推接收手的抓位，在 LingBot 第一次动作前提示递出手留出相应区域。

P1 works backward from the task goal to find where the receiving hand needs to grasp the object. Before LingBot moves, the controller tells the other hand which region to leave free.

## 服务器运行 / Server runs

在仓库根目录使用[已有 RoboTwin 环境](../README.md)。脚本会激活 `.venv-robotwin`。先在 CPU 上构图并检查装配推理。Use the existing RoboTwin setup from the repository root. The script activates `.venv-robotwin` when present. Start with the CPU checks.

```bash
git switch taskgraph
git pull --ff-only origin taskgraph
bash taskgraph/p1/run.sh cpu
cat logs/taskgraph/p1/insertion_query.json
```

插槽要求积木下端空闲，接收手应抓上端，递出手先抓下端。用下面的命令核查冲突和证据。The socket needs the lower end free. The receiver takes the upper end, so the donor starts low. Check a conflicting request and a cited training record.

```bash
db=logs/taskgraph/p1/prior/knowledge.sqlite
python3 -m taskgraph.p1 query --db "$db" --task insert_block --receiver low
python3 -m taskgraph.p1 trace --db "$db" --id trial:release_220000_low_high
```

**终端 1 / Terminal 1**　已有 LingBot 服务可以跳过。默认地址为 `127.0.0.1:19286`。如需修改，在两个终端设置相同的 `P1_ENDPOINT`。可用 `VLA_GPU` 和 `SIM_GPU` 分配两张显卡。Skip this step if the LingBot EEF service is already running. Set `P1_ENDPOINT` in both terminals to change the address. Use `VLA_GPU` and `SIM_GPU` to select separate devices if available.

```bash
bash taskgraph/p1/run.sh serve
```

**终端 2 / Terminal 2**　在同一场景中，分别用原始指令和图谱指令运行 LingBot。检查 `smoke/` 下的 `queries.jsonl` 和 `decisions.jsonl`，确认第一次查询发生在动作 0，核对 `call_lingbot` 中的指令、实测接触和录像。Run LingBot twice on the same scene, once with the original instruction and once with the graph’s instruction. Check the first query at action 0, the instruction in `call_lingbot`, the contacts and the video.

```bash
bash taskgraph/p1/run.sh smoke
```

检查后运行 `all`。它会复用已完成的检查，采集训练交互，重新构图并执行小规模评测。装配单独运行。After inspection, `all` resumes the smoke run, collects training interactions, rebuilds the graph and runs the pilot. Run assembly separately.

```bash
bash taskgraph/p1/run.sh all
bash taskgraph/p1/run.sh assembly
```

`native` 使用原指令，`geometry` 选择相隔最远的可行抓位，`flat` 直接查表，`graph` 沿图谱推理。Compare the original instruction, geometric separation, flat lookup and graph reasoning on matched resets.

| 命令 / Mode | 试验数 / Trials | 设计 / Design |
|---|---:|---|
| `smoke` | 2 | 与后续评测共用首个积木交接种子，2 次结果单列。The first block seed also appears in the pilot. Keep the smoke results separate. |
| `train` | 30 | 每项 3 个新布局，积木 6 种抓位组合，麦克风 4 种。Use three new layouts per task. Test six grasp combinations per block layout and four per microphone layout. Only the graph changes. |
| `pilot` | 60 | 积木交接、麦克风交接、双块堆叠各 5 个官方种子，每个种子 4 组。检查堆叠任务是否误收交接建议。Five official seeds each for two handoffs and a stacking control, four methods per seed. |
| `assembly` | 20 | 自定义 45° 插槽，5 个种子，4 组。原生成功后还需满足 [P0 装配公差](../p0/README.md)。Five seeds and four methods on the custom 45° socket. Apply the P0 tolerances in addition to native success. |

默认输出到 `logs/taskgraph/p1`。改变代码、模型、配置或预算后，用第二个参数指定新目录。相同配置可以续跑。Use the second argument for a fresh directory when changing the code, model or budget. Resume with the same settings. Set `LINGBOT_MODEL_PATH`, `LINGBOT_ROBOT_CONFIG` and `ROBOTWIN_ASSETS_PATH` for custom installations. 用 `P1_CHECKPOINT` 声明模型版本，服务接口只校验输入输出格式。Set `P1_CHECKPOINT` to record the actual revision. The endpoint contract does not verify weights.

## 图谱与执行 / Graph and execution

1. **构图 / Build.** 任务连接目标、技能、前置条件、效果、角色和接触区。初始图只收录[历史训练集](../results/scripted.csv)的 24 条脚本记录，保留成功和失败。P0 的 312 次开发试验和评测数据均不入图。The graph links goals to skills, preconditions, effects, roles and contact regions. The 24 historical training rows have frame ranges only. New training trials link to video, per-frame poses, actions and contacts. Exclude P0 development and evaluation data.
2. **推理 / Query.** 沿目标、效果、前置条件逆向查找技能。筛掉占用接收区或未通过路径检查的候选。每对抓位至少需要 3 个布局，优先使用 VLA 交互，按 `(命中次数 + 1) / (尝试次数 + 2)` 排序。证据不足或并列时保留原指令。Exclude receiver conflicts and failed path checks. For each grasp pair, prefer VLA evidence from at least three layouts. Count a VLA hit only when the first grasp, lifted grasp and receiver contacts match the assignment and the handoff succeeds. Rank by `(hits + 1) / (attempts + 2)`. Scripted handoffs supply a separate prior. Ties or insufficient evidence return the original task instruction.
3. **执行 / Execute.** 一个控制器协调双臂，共用冻结的 LingBot 策略，默认只改语言。每次最多执行 10 个 VLA 动作，阶段切换时重新推理。检测到抓错、抓空或掉落时，最多纠正一次。One controller coordinates both hands. The shared frozen LingBot policy receives three RGB views, the robot state and the instruction. The simulator executes EEF16 actions and determines success. A stage change discards the remaining predictions. Contact errors allow one correction by default.

## 查验结果 / Inspect results

- `prior/` 和 `trained/` 各含 `knowledge.sqlite`、`graph.json`、`queries.jsonl`。Use `trace` with a new trial ID and `--frame 0` to inspect the reset pose in the updated graph.
- 每次试验的 `events.jsonl` 与 `rollout.mp4` 逐帧对应。Frame 0 is the reset. Compare `prediction` and `executed` with measured contacts. Check `trial.json` for outcomes and file hashes.
- 在 `pilot/episodes.csv` 核对建议覆盖率、首次抓位与失败阶段。`guided_calls` 为零表示没有改写指令，结合 `abstentions` 检查原因。If `guided_calls` is zero, inspect `abstentions`. Read `pilot/pilot_pairs.csv` and `pilot/summary.json` for paired differences and projected runtime. Keep `assembly/assembly_pairs.csv` separate.

## 可选对照 / Optional comparisons

默认给定接收区。用 `--mode predicted` 根据初始夹爪位置估计接收区，结果单列。预测和路径检查使用仿真状态。The default uses an assigned receiver region. Run the reset-distance heuristic in a separate directory. Both the heuristic and path checks use simulator state.

```bash
source .venv-robotwin/bin/activate
python3 -m taskgraph.p1 run --study pilot --scenes 5 --mode predicted \
  --db logs/taskgraph/p1/trained/knowledge.sqlite --out logs/taskgraph/p1-predicted
```

- `P1_CONTROL=axis bash taskgraph/p1/run.sh all logs/taskgraph/p1-axis` 另测混合控制，接近时沿物体轴向最多修正 25 mm。This hybrid control can shift the approaching gripper by up to 25 mm along the object axis. The default `language` executes unmodified predictions.
- 默认使用本地规则推理，无需调用付费规划器。仅在允许付费和上传头部相机图像时，为 `run` 设置 `DASHSCOPE_API_KEY` 并传入 `--planner qwen --allow-paid`。Enable Qwen with both flags and the key only if paid calls and sending head images to DashScope are authorized. The default script makes no paid planner calls.
