# TaskGraph · RoboTwin 双臂协作实验

This fork adds RoboTwin baselines, scripted handoffs and a task graph that guides a frozen LingBot policy. Run CPU checks before launching the simulator.

所有命令在仓库根目录执行。P0 用 RoboTwin 运动规划器做脚本对照。P1 在执行前查询图谱，把抓位要求传给冻结的双臂 LingBot 策略。

[Paired results and online replay / 实验数据与在线复现](results/README.md)

## 研究计划与服务器复现 / Research and Server Runs

[研究方案和服务器 Codex 任务](experiments/README.md) · [Research protocol and server handoff](experiments/README.en.md) · [实验清单 / Checklist (CSV)](experiments/checklist.csv)

[P0 服务器运行说明 / Server runs](p0/README.md)

在原仿真环境中运行 `bash taskgraph/p0/run.sh smoke`，复核历史结果和首组低、高抓位。P0 的四组在线对照单独启动。

Run `bash taskgraph/p0/run.sh smoke` in the existing simulation environment to check the historical results and the first low/high pair. A separate online command runs all four paid conditions.

[P1 任务知识图谱与 LingBot 闭环执行 / Task graph and LingBot control](p1/README.md)

运行 `bash taskgraph/p1/run.sh cpu` 检查构图和推理。启动 LingBot 后运行 `bash taskgraph/p1/run.sh smoke`，比较同一场景中的原始指令和图谱指令。P2 和 P3 仍在规划中。

Run the P1 CPU checks to inspect the graph and query path. With LingBot running, use the smoke test to compare the original and graph-guided instructions on one scene. P2 and P3 are planned.

## 1. CPU 自检

```bash
git clone -b taskgraph --single-branch https://github.com/Brown-yang/RPent.git
cd RPent
python3 -m unittest discover -s tests/unit_tests/tooling -p test_taskgraph.py -v
python3 -m taskgraph.run dry --batch
python3 -m taskgraph.handover design --scenes 40
python3 -m taskgraph.knowledge query
```

建议 Python 3.11。以上命令不下载权重、不调用模型。dry 从当前版本的 demo_randomized.json 读取交接积木、交接麦克风和两块堆叠的 15 组官方任务与种子。空库能检索候选技能链，但没有训练证据时拒绝推荐抓位。

## 2. GPU 官方基线

在 Linux 上准备 uv、Git、C++ 编译器、NVCC 和支持 Vulkan/EGL 的 NVIDIA 驱动。setup 访问 GitHub、PyPI 和 Hugging Face，创建独立的 .venv-robotwin。RPent 安装器已包含 RoboTwin 运行包。留意模型和仿真资源的磁盘空间。

```bash
python3 -m taskgraph.run setup
source .venv-robotwin/bin/activate
export SIM_GPU=0 VLA_GPU=1
# 按实际服务修改模型，并在终端安全配置密钥
export MODEL=openai:gpt-5.5
python -m taskgraph.run check
python -m taskgraph.run run --task handover_block --seed 100001
python -m taskgraph.run index
```

check 和 run 会调用配置的模型服务，可能产生费用。不要提交密钥。自建接口可使用 MODEL=openai-chat:模型名 并设置 OPENAI_BASE_URL。可覆盖 LINGBOT_MODEL_PATH 和 ROBOTWIN_ASSETS_PATH。默认从公开记忆库加载经验，可用 MEM_REV 固定版本。用 --memory 指定本地知识库时须核查其中没有测试任务配方。

单次运行稳定后用 python -m taskgraph.run run --batch 跑 15 组。运行命令和结果保存在 logs/taskgraph。index 读取 task.json、actions.jsonl 和 predictions.jsonl，写入 episodes.sqlite。环境判定为空、任务失败和启动异常分别处理。n_vla 为实际 VLA 动作数，n_tool 为工具计算动作数。保留失败样本。不要用规划器的结束声明替代环境成功判定。

## 3. 配对实验

```bash
source .venv-robotwin/bin/activate
CUDA_VISIBLE_DEVICES=0 python -m taskgraph.handover simulate --scenes 1
CUDA_VISIBLE_DEVICES=0 python -m taskgraph.handover simulate --scenes 40
python -m taskgraph.handover report --scenes 40
python -m taskgraph.knowledge build --input logs/handover --split pilot
```

先确认单场景的四个分支能完成，再扩展到 40 个初始场景。首次自定义场景种子为 210000。每个种子重置四次，改变左右臂目标接触带，同一场景所有分支复用初始位姿。记录初始状态摘要、接触点编号、阶段状态和结果。臂的持有判定要求物体离台、短时稳定且指定夹爪存在接触。阈值为先导值，正式实验前需要核验。程序在首次异常停止，修复后重跑时跳过已保存分支。配置改变时使用新的 --out 目录。不要并发写入同一目录。

Each new simulation writes a head-camera MP4 and a frame-aligned JSONL trajectory next to its result. 新仿真在结果文件旁保存头部相机 MP4 和逐帧 JSONL 轨迹。复用旧结果不会补录视频。

report 比较异区与同区的成功率差，按场景重采样得到区间。主分母是全部尝试。初始摘要不符、阶段标签矛盾或分支缺失均拒绝汇总。摘要是有限状态指纹，不保证全部物理状态相同。该任务要求交接，不适合比较独立完成和协作。注意这些结果属于脚本干预，不能作为 VLA 策略实测成绩。

## 4. 离线知识图谱与规划

```bash
CUDA_VISIBLE_DEVICES=0 python -m taskgraph.handover simulate --start 220000 --scenes 6 --out logs/train
python -m taskgraph.knowledge build --input logs/train --split train
python -m taskgraph.knowledge query --receiver low
python -m taskgraph.knowledge query --receiver high
```

SQLite 保存任务、技能、谓词、时序边和试验记录。用前置条件和动作效果连接不同任务的技能。只有 train 数据进入条件概率统计。相同种子、相同初始状态不能跨集合。每批只导入一次。推荐时比较两种抓位从抓取到交接的联合成功率，并单独输出已抓取条件下的交接概率。每种候选少于 5 次或结果持平时不作推荐。图谱规则由人工初始化，衔接统计来自采集数据。

分工效用可通过以下接口单独检查。示例数字仅为接口演示。

```bash
mkdir -p logs
echo '[{"name":"A","kind":"solo","feasible":true,"success":0.7,"cost":0.2},{"name":"AB","kind":"team","feasible":true,"success":0.8,"cost":0.4}]' > logs/plans.json
python -m taskgraph.knowledge plan --input logs/plans.json --weight 0.1
```

success 是完整任务成功率估计，cost 是归一化代价。评分采用 success 减去权重乘 cost。两类均可行时报告最优双臂与最优单臂的差值。同分优先单臂。全部不可行时返回重新规划。完整任务预测器、在线工具接入、自由分工场景、异构分臂策略和插销装配环境仍需开发。

[RPent RoboTwin](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html) · [Planner](https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html) · [Trajectory format](https://rpent.readthedocs.io/en/latest/rst_source/guides/flywheel.html)
