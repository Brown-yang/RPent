# P0 · 抓位干预实验 / Grasp interventions

[研究方案](../experiments/README.md) · [Protocol](../experiments/README.en.md) · [Checklist](../experiments/checklist.csv)

## 服务器复现 / Server runs

在仓库根目录执行。脚本优先使用 `.venv-robotwin`。CPU 检查需要 Python 和 NumPy。仿真沿用[原环境](../README.md)的 GPU、RoboTwin 0.1.3、cuRobo 和资源。核对[历史补丁](../results/runtime.patch)与渲染设置。脚本记录相关文件的哈希，不修改已装软件。

Run from the checkout root. The launcher selects `.venv-robotwin` when present. CPU checks require Python and NumPy. For simulation, reuse the [GPU setup](../README.md) with RoboTwin 0.1.3, cuRobo and assets. Check the [runtime patch](../results/runtime.patch) and rendering configuration against the previous run. The launcher records runtime file hashes and leaves installed packages unchanged.

```bash
bash taskgraph/p0/run.sh smoke
```

先跑 CPU 回归、原 2 × 2 重放和新低、高抓位各一次，共 6 次仿真。查看 `logs/taskgraph/p0-smoke/contact/` 下的 `contact_matrix.csv`、各次 `trial.mp4` 与 `events.jsonl`。若 `contact_summary.json` 中的 `revisit_control` 为真，先检查规划失败、夹爪连杆名和接触点。仅做离线检查可用 `bash taskgraph/p0/run.sh cpu`。

The smoke test runs the CPU checks, four historical branches and one low/high pair. Inspect `contact_matrix.csv`, each `trial.mp4` and its `events.jsonl` under `logs/taskgraph/p0-smoke/contact/`. If `contact_summary.json` flags `revisit_control`, inspect planning failures, gripper link names and contacts before scaling. Use `bash taskgraph/p0/run.sh cpu` for offline checks alone.

开发集使用 240000–240011，右手固定在低位接取积木。共 24 次抓位干预、144 次通道试验和 144 次定向插入。冒烟测试与开发集重叠，不能累加。

The development study fixes the right receiver low and uses seeds 240000–240011. It contains 24 interventions, 144 passage trials and 144 insertions. Exclude overlapping smoke trials from totals.

```bash
bash taskgraph/p0/run.sh dev
python3 -m taskgraph.p0 report --out logs/taskgraph/p0-dev/study
```

每批保留 `manifest.json`、清单副本和 `episodes.csv`。同一命令可续跑，已完成的试验会核验帧数，脚本中断的目录移至 `incomplete_*`。更改代码、运行环境或设计时使用新目录。脚本的第二个参数可指定目录。配对缺失、初态指纹或资源版本不一致时停止汇总。

Each study saves a manifest, checklist copy and episode table. Repeat the same command to resume. The runner checks completed frame counts and archives interrupted scripted trials under `incomplete_*`. Pass a new directory as the launcher's second argument after changing the code, environment or design. Reports reject incomplete pairs and mismatched resets or assets.

按需检查单个布局或只列出通道计划。Use these commands for a single layout or a design preview.

```bash
python -m taskgraph.p0 simulate --suite all --scenes 1 --out logs/taskgraph/p0-one
python -m taskgraph.p0 design --suite passage --scenes 12
```

## 判据与输出 / Scoring and evidence

| 证据 / Evidence | 解释 / Interpretation |
|---|---|
| `events.jsonl` | 脚本帧号从 0 开始，对应视频。在线帧 0 是重置，后续每次原生动作记录一帧。Scripted frames index the movie from zero. Online frame 0 is reset, followed by one state sample per native action. |
| `contact_matrix.csv` | 原生低、高接触点分别在物体局部 z 轴的 −70、+70 mm。中部抓位平移接近和抓取位姿。Local z anchors are −70, 0 and +70 mm. The middle grasp translates the approach and grasp poses. |
| `candidate_trials.csv` | 提起后，左手持物穿过左偏或右偏 55 mm 的临时物理通道，全程不得碰柱。开口 110 mm，布局偏移 ±2 mm 以内。The lifted block must cross the selected 110 mm opening without hitting a post. The center shifts 55 mm left or right with up to 2 mm of layout variation. |
| `insertion_candidate_trials.csv` | 交接后放入 0° 或 45° 的方形插槽。原生成功外，底端径向误差 ≤8 mm、高度误差 ≤5 mm、两个轴的方向偏差均 ≤10°。The 0° or 45° socket requires native success, bottom-point radial error ≤8 mm, height error ≤5 mm and both axis errors ≤10°. |
| `headroom.csv`, `insertion_headroom.csv` | 每个条件每个候选重复两次。最优均值减去固定高抓均值。严格反转率只看两侧均有唯一最优者的布局。Each candidate runs twice per condition. The gap compares the best repeat mean against the fixed high grasp. Strict reversals require unique winners under both constraints. |
| `summary.json` | 平局和全失败均计入。重复一致性是两次成败相同的候选比例。Ties and all-failure requests remain in the mean. Agreement is the fraction of candidates with matching outcomes across repeats. |

夹爪张开后，指令值首次降至 0.5 或以下时记为闭合。只统计第一次闭合窗口。稳定持有要求连续三帧有物理接触、抬升超过 25 mm、位移小于 3 mm。脚本还会静置 12 步复核。优先报告稳定持有区域，否则取首次接触。跨区或恰在分界记 `boundary`，无接触记 `none`，未闭合或缺测记 `unknown`。缺测和失败仍在全样本分母内。

Closure marks the first gripper command at or below 0.5 after opening. Measure the first closure window only. A stable hold needs three consecutive contact samples lifted over 25 mm with under 3 mm drift. Scripts also check 12 settling steps. Prefer the hold region, falling back to the first contact. Keep mixed or threshold contacts (`boundary`), observed misses (`none`) and missing data or no closure (`unknown`) separate. The all-trial hit rate retains failures and unknowns.

## 在线四组对照 / Paid online comparison

先检查通道和插入的改进空间。若 `revisit_design` 为真，在开发集调整任务。在线运行单独计费，先按[历史配置](../results/README.md)启动同一个冻结 LingBot 服务，并在终端设置 `DASHSCOPE_API_KEY`。下面的命令只运行一个种子的四个条件。中断后先核对账单与原始记录，程序不会自动重发未完成的付费试验。

Review both headroom estimates first. A `revisit_design` flag calls for development-only changes. Start one frozen LingBot endpoint with the [historical configuration](../results/README.md) and export `DASHSCOPE_API_KEY` in the shell. This paid command runs four conditions for one seed. Review costs and logs after interruption. Incomplete paid trials never retry automatically.

```bash
source .venv-robotwin/bin/activate
export ROBOTWIN_ASSETS_PATH="${ROBOTWIN_ASSETS_PATH:-$HOME/.robotwin/assets}"
python -m taskgraph.p0 online --seed 100001 --receiver low --allow-paid \
  --am-endpoint 127.0.0.1:19286 --out logs/taskgraph/p0-online-100001
```

`interface_pairs.csv` 对照原始规划器、单条图谱提示、几何直控和图谱直控。接收区由实验指定，实际右手接触另记。两种直控利用仿真真值，在策略接管前执行一次左手抓取和抬升，计入环境动作预算。失败后由原策略从当前状态继续。每段路径最多采样 25 个关节路点，保留终点。直控命中取策略接管前的 `treatment_measured`。原生结果见 `native`，缺失时留空。若两种直控推荐相同，不能据此推断图谱优势。

`interface_pairs.csv` compares the base planner, one graph hint, geometric control and graph control. The experiment sets the target region for the right gripper and records actual contact separately. In both direct-control conditions, the left gripper uses simulator poses to grasp and lift the block once. These actions count toward the episode budget. The policy takes over even if the grasp fails. Each path uses up to 25 joint waypoints including the endpoint. Direct hits use `treatment_measured` at takeover. Missing verdicts leave `native` blank. Identical recommendations cannot establish a graph advantage.
