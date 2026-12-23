# RoboTwin handover_block · 2026-12-23

Both planners succeeded on seed 100002 only, for **1/5 (20%) each**. Both runs used the same frozen LingBot-VLA policy. The experimental planner received an extra grasp recommendation. Five paired scenes provide no evidence of improvement and cannot establish equivalence.

**原始组与图谱提示组均为 1/5（20%）**。两组都只在种子 100002 成功。成功场景的 267 个动作逐项相同。其余场景首次出现动作差异时，一组继续调用 VLA，另一组改用工具。5 对既有场景不足以证明两种策略等效。

## Results / 分批结果

| Batch / 批次 | Scenes / 场景 | Outcome / 结果 |
|---|---:|---|
| Initial policy / 早期自主基线 | 5 | 2/5 |
| Scripted pilot / 脚本配对 | 40 | 64/160 |
| Scripted training evidence / 图谱训练证据 | 6 | 12/24 |
| Scripted held-out trials / 独立脚本测试 | 6 | 8/24 |
| Frozen recommendations / 离线选取 | 6 | 8/12 |
| Online original / 在线原始组 | 5 | 1/5 |
| Online advice / 在线图谱提示组 | 5 | 1/5 |

- [scripted.csv](scripted.csv) records all four donor and receiver combinations per scene. In the pilot, opposite contact bands yielded 64/80 placements and identical bands 0/80. Each scene shares one initial state across its four trials.
- [recommendations.csv](recommendations.csv) selects one donor band per scene and receiver band from the same 24 held-out trials. Its 12 outcomes are a subset. The fixed opposite-band rule made identical choices. Uniform choice has expected success 33.3% from the observed pairs.
- [policies.csv](policies.csv) keeps the early CPU inference baseline separate from the paired GPU runs. Native environment success determines the outcome. Of eight online failures, six reached the planning deadline, one stopped with finish and one hit the response limit.
- [actions.csv](actions.csv) compares action sources and full vectors from the start of each online pair. All five pairs have at least 100 matching actions.

脚本配对中，异区抓取放置成功 64/80，同区为 0/80。训练和测试各使用 6 个新场景，种子和初始状态均不重叠。离线推荐从 24 条测试轨迹中选取 12 条，不能重复计入样本。推荐与固定异区规则逐条相同。随机选择的 33.3% 是按实测轨迹计算的期望值。

早期基线使用 CPU 推理和不同的回复预算，单独列出。在线对照只按环境原生判定统计。8 次失败中有 6 次规划超时、1 次调用 finish 但任务未完成、1 次模型回复截断。100003 提示组在第 270 步触发回复上限，保留该轮失败，修复本地汇总后继续剩余轮次。两组前 100 步的动作来源和向量都一致。

## Reproduction / 复现

Runs used taskgraph revision 5a58f2285 plus local recording and adapter changes. The online comparison used an A100, Python 3.11, Qwen qwen3.8-flash, LingBot-VLA-RoboTwin-EEF-ckpt1500, demo_randomized, a 1,200 s planning limit and 16,384 output tokens per reply. The [experiment launcher](../online.py) reconstructs the two recommendations in memory from the 24 train rows. Its rendered prompts matched all 10 recorded system prompts. It leaves the task instruction to the action model unchanged.

实验使用 taskgraph 分支 5a58f2285，另加录像和适配代码。图谱提示只追加给千问，不强制底层动作模型使用推荐抓位。两组均采用相同模型、时限和记忆版本。按原始轨迹逐对检查任务语言、初始机器人状态和三路初始图像。所有配对均一致。

Follow the [setup guide](../README.md). Start the LingBot service separately, export DASHSCOPE_API_KEY in your shell and use a fresh output directory for each paid run. Run graph first for odd seeds and base first for even seeds. Replace 100001 with each of 100002 through 100005 and use distinct directories.

先按[部署说明](../README.md)准备仿真资源，启动独立 LingBot 服务，在终端设置 DASHSCOPE_API_KEY。云端推理会产生费用。奇数种子先跑图谱提示组，偶数种子先跑原始组。每轮使用新的输出目录。

```bash
source .venv-robotwin/bin/activate
python -m taskgraph.online --arm graph --seed 100001 --output-dir logs/replay/100001_graph
python -m taskgraph.online --arm base --seed 100001 --output-dir logs/replay/100001_base
```

For scripted training and testing, [runtime.patch](runtime.patch) records changes to isolated copies of the installed RoboTwin and cuRobo packages. It handles missing grasp poses, surfaces planner exceptions and copies the IK success mask. Use a disposable copy and check the patch before applying it. The low-memory run used raster rendering with the head camera only. The corrected run reused the original seeds and was counted once.

脚本训练与测试在独立副本中应用补丁。补丁处理无可用抓位、规划异常和 IK 成功掩码共享问题。低显存采集采用光栅渲染，仅记录头部相机。修复后按原种子重跑，统计只计一次。两个分支在运动前规划失败，只留下首尾帧。

The private Hugging Face dataset RPent-taskgraph-handover contains 223 MP4 files and a SHA-256 manifest. The public tables contain no video payloads, credentials, raw planner transcripts or model weights.

223 段 MP4 及校验清单保存在 Hugging Face 私有数据集 RPent-taskgraph-handover。公开结果不包含视频、密钥、规划器原始对话或模型权重。
