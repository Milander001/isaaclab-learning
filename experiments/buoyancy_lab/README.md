# 浮力块实验：从外力到仿真运动

**初次使用请先读 [从这里开始.md](从这里开始.md)。包内主要 Python 文件均已添加中文分段注释，包括坐标、单位、张量形状和运行顺序。**

适用目标：云服务器现有 Isaac Lab 2.1.1 + Isaac Sim 4.5。

这是一个不带强化学习的物理接口练习。先知道力是否施加正确，再接 PPO。
用户已在云端跑通原有四组实验，生成高度与理论预测的对照图。新加的扰动与 PD 实验通过了本地公式和语法检查，仍需在云端做一次短时验证。

## 实验假设

- 方块边长 0.2 m，排水体积 0.008 m³ = 8 L。
- 静水密度 1000 kg/m³，g = 9.81 m/s²，因此浮力为 78.48 N。
- 始终完全浸没；没有自由液面、海底或实际接触。z 是向上的世界坐标，不是向下为正的水深。
- 水不是可视化水体，而是我们每步计算并施加的力；这不是 CFD。
- 方块保留刚体碰撞形状供 PhysX 初始化；没有地板，方块彼此相隔，不会发生接触。
- 只添加竖直线性阻力 F_drag = -c*v_z；无附加质量、流场、传感器噪声或姿态控制。
- 重力由 Isaac Sim 负责；脚本额外施加浮力、阻力、推力，不重复添加重力。
- 所有方块初始 z=1 m、速度为零、初始姿态为单位四元数，外力作用于质心且力矩为零。

## 四组对照

| 名称/颜色 | 质量 | 阻力系数 | 恒定竖直推力 | 预期 |
|---|---:|---:|---:|---|
| sink 蓝色 | 9.6 kg | 0 | 0 | 浮力小于重力，加速下沉 |
| rise 橙色 | 6.4 kg | 0 | 0 | 正浮力，加速上浮 |
| drag 绿色 | 6.4 kg | 32 N·s/m | 0 | 正浮力，速度趋近 0.4905 m/s |
| balance 紫色 | 6.4 kg | 32 N·s/m | -15.696 N | 净力为零，保持初始高度 |

balance 是已知模型下的恒定前馈配平，不是位置反馈控制器。它不会主动返回被改变后的目标位置，也不证明抗扰动稳定性。PD 高度反馈是本包新增的下一步实验。

连续模型：m*dv/dt = rho*V*g - m*g + thrust - c*v。

默认 2 秒后解析预测（仿真离散积分会有小偏差）：

| 名称 | z (m) | v_z (m/s) |
|---|---:|---:|
| sink | -2.2700 | -3.2700 |
| rise | 5.9050 | 4.9050 |
| drag | 约 1.8829 | 约 0.4905 |
| balance | 1.0000 | 0.0000 |

方块到负高度仍然运动是预期现象：没有地面，且始终假设完全浸没。

## 上传与首次运行

将整个 buoyancy_lab 文件夹上传到云服务器 `/home/ubuntu/buoyancy_lab`。
不要只上传 run_buoyancy.py，它依赖旁边的 physics.py 和 report.py。
已有服务器环境无需安装 Docker、重新下载 Isaac Sim 或更新驱动。

如果后来又出现 CUDA 非法内存访问，先关闭当前仿真进程；用 `--case sink --duration 0.1 --headless` 做短测试，并提供**第一条错误之前的最后一个阶段标记**。目前原四组实验已经由用户跑通。

首先在云服务器终端运行：

```bash
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/ubuntu/IsaacLab
./isaaclab.sh -p /home/ubuntu/buoyancy_lab/run_buoyancy.py --case all --duration 2 --headless
```

程序在启动初始化后模拟 2 秒，保存结果并自动退出；不需要长时间挂着。
默认输出在 `/home/ubuntu/buoyancy_lab/results/<时间戳>/`，控制台打印准确路径。

输出包括：

- 四个 CSV：逐步记录时间、高度、速度、解析预测、力分量。
- comparison.svg：实线为实际仿真，虚线为连续模型解析预测，可下载到本机浏览器打开。
- summary.json：完成步数、是否中断、参数、最终状态、与解析解的最大误差。

CSV 的阻力列是采样时刻速度对应的阻力，不是上一步施加力的回溯记录。

## 如何判断结果

先看 sink 向下、rise 向上、drag 的速度趋于平稳、balance 高度近似不变。
然后检查曲线：实线应与同色虚线接近，不要求逐点完全相等。
如果偏差很大，先查步长、重力是否重复计算、力坐标系和缓冲区写入，不要开始训练。
必要时把 `--dt 0.008333333333333333` 改成 `--dt 0.004166666666666667`，看积分误差是否缩小。

## 看图形窗口（可选）

在云桌面终端中去掉 --headless。第一次建议只看一个方块：

```bash
./isaaclab.sh -p /home/ubuntu/buoyancy_lab/run_buoyancy.py --case drag --duration 5
```

有窗口时程序会尽量按仿真时间播放，结束后关闭。它不录制视频。
窗口中没有水面或海底；单靠画面不易判断速度，请以图表为主。

## 只需要先读六个步骤

run_buoyancy.py 中的循环：

1. `block.data.root_lin_vel_w`：读取速度。
2. `case.external_force_z(...)`：计算浮力 + 推力 - 阻力；没有再减 m*g。
3. 将世界坐标的力转换到机体坐标。
4. `set_external_force_and_torque` 和 `write_data_to_sim`：设置并提交外力。
5. `sim.step()`：推进物理仿真。
6. `block.update(dt)`：更新供下一次读取的状态。

你应能解释：改了什么输入、预期怎样、实际是否符合；不要求逐行背代码。

## 新实验：短时扰动后，恒定配平与 PD 的区别

这个实验使用 `run_disturbance.py`，保持原来的四组对照不变。在同一个物理世界创建两块质量、浮力、阻力完全相同的正浮力方块，初始高度均为 1 m。两者均施加恒定向下配平推力 `m*g-F浮=-15.696 N`，抵消静止时的正浮力。

在模拟时间 0.5–0.8 s，给两块方块施加**相同的额外向上 30 N 外力**。紫色方块只保留配平推力；绿色方块另外施加 `F_PD = Kp*(z_target-z) - Kd*v_z`。`z` 是向上为正的世界坐标；绿色方块高于目标或正在上升时，修正力向下。阻力 `-c*v_z` 两组都有。仿真器自动施加重力，不要在提交外力时重复计算。

| 文件 | 修改职责 |
|---|---|
| `control_physics.py` | 扰动时段、扰动力、PD 公式和参数 |
| `run_disturbance.py` | 创建两块方块，每步读取状态、算外力、推进仿真和存 CSV |
| `plot_disturbance.py` | 画高度、竖直速度、PD 修正力对照图 |
| `test_control_physics.py` | 在本机检查公式的方向和边界时间，不需要 Isaac Sim |

将这些文件与原来的 `physics.py` 一起提交到 GitHub 仓库 `isaaclab-learning/experiments/buoyancy_lab/`。云服务器开机后，在已经克隆的仓库里运行：

```bash
cd /home/ubuntu/isaaclab-learning
git pull --ff-only
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd /home/ubuntu/IsaacLab
./isaaclab.sh -p /home/ubuntu/isaaclab-learning/experiments/buoyancy_lab/run_disturbance.py --duration 4 --headless
```

这里的仓库路径以你的实际克隆位置为准。命令只模拟 4 秒，软件启动可能花更长的真实时间；结束后输出 `Saved` 和 `Plot` 路径，下载 `disturbance_comparison.svg` 到本机打开。图像不是视频，`--headless` 没有可见窗口。

预期：扰动前两组都停在 1 m；扰动期间两组一起上升；扰动结束后，紫色在阻力作用下逐渐停在**新的较高高度**，绿色在反馈作用下向原目标高度恢复。若画面和曲线不符合，先检查终端输出和 CSV。PD 的 Kp/Kd 可以通过 `--kp`、`--kd` 调节；`--kp 0 --kd 0` 会使两组行为相同，便于自检。

这是手写反馈控制，不涉及策略网络、奖励或强化学习；掌握“观察状态→施加动作→环境变化”的闭环后，再学习 DirectRLEnv 和 PPO。

## 本机检查与来源

无需 Isaac Lab 的检查：`python3 -m unittest discover -s buoyancy_lab -p 'test_*.py'`。
不会替代实际 GPU 仿真验证。

参考：Isaac Lab v2.1 的 RigidObject 教程与 v2.1.1 API；本实验是新增的教学模型，不是论文的完整 AUV 水动力复现。
https://isaac-sim.github.io/IsaacLab/v2.1.0/source/tutorials/01_assets/run_rigid_object.html
https://github.com/isaac-sim/IsaacLab/tree/v2.1.1
