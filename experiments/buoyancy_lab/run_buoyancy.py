"""Four controlled buoyancy experiments for Isaac Lab 2.1.1 / Isaac Sim 4.5.
Run through isaaclab.sh -p; AppLauncher MUST precede simulator imports.
"""
# 文件职责：实验入口，必须在已安装 Isaac Lab 的服务器环境中运行。
# 阅读顺序：启动程序 → 配置世界 → 创建方块 → 初始化 → 仿真循环 → 保存结果。
# 下列是 Python 标准库：参数解析、CSV 表格、日期、JSON、数学、路径、计时。
# 注意这篇文章中[1,1,3]分别是
#| 维度 | 长度 | 本脚本中的含义 |
#|---|---:|---|
#| 第一维 | 1 | 这个对象包含 **1 个实例** |
#| 第二维 | 1 | 这个实例有 **1 个刚体**需要施加力 |
#| 第三维 | 3 | 一个力有 **X、Y、Z 三个分量** |
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time

# AppLauncher 负责启动 Isaac Sim 应用。这里先导入启动器，不能提前导入后面的仿真对象。
from isaaclab.app import AppLauncher
# 从同文件夹 physics.py 读取物理参数。这个文件只计算公式，不负责启动仿真。
from physics import BUOYANCY, CASES, G, RHO, SIDE, VOLUME, Z0

# ===== 第 1 部分：读取终端参数 =====
# 例如 --case drag 只运行阻力组；省略参数时使用 default 指定的值。
parser = argparse.ArgumentParser(description=__doc__)
# all 表示全部四组；*CASES 展开字典中的 sink、rise、drag、balance。
parser.add_argument('--case', choices=['all', *CASES], default='all')
# duration 是模拟世界经过的秒数，不包含应用启动耗时。
parser.add_argument('--duration', type=float, default=2.0, help='Simulated seconds')
# dt 是一个物理步的秒数；默认 1/120 秒，即每模拟 1 秒推进 120 步。
parser.add_argument('--dt', type=float, default=1.0 / 120.0)
# 不传 output 时自动生成结果目录；若手动指定，需要是尚不存在的新目录。
parser.add_argument('--output', type=Path, default=None)
# fast 仅取消图形播放的等待，不改变物理步长；headless 模式本来就不等待。
parser.add_argument('--fast', action='store_true', help='Do not pace graphical playback')
# 加入 Isaac Lab 自带的 --headless、--device 等启动参数，不需要自己重复定义。
AppLauncher.add_app_launcher_args(parser)
# args 保存最终参数；随后拒绝负数、零、无穷大等不合法的时长和步长。
args = parser.parse_args()
if not math.isfinite(args.duration) or args.duration <= 0:
    parser.error('--duration must be finite and positive')
if not math.isfinite(args.dt) or args.dt <= 0:
    parser.error('--dt must be finite and positive')

# ===== 第 2 部分：真正启动 Isaac Sim =====
# 这一步会加载引擎、扩展和 GPU，通常比两秒实验本身耗时更长。
launcher = AppLauncher(args)
simulation_app = launcher.app

# try/finally 确保脚本结束或异常时，尽量关闭仿真应用。
try:
    # Imports that require the simulator must stay AFTER AppLauncher.
    # ===== 第 3 部分：应用启动后才能导入的仿真组件 =====
    # torch 提供 GPU 数组（张量）；sim_utils 是给 isaaclab.sim 起的简短名字。
    import torch
    import isaaclab.sim as sim_utils
    # RigidObjectCfg 是刚体设置表；RigidObject 根据设置创建并管理实际刚体。
    from isaaclab.assets import RigidObject, RigidObjectCfg
    # 四元数工具用于把世界坐标的力转换为机体坐标；现在无需推导四元数公式。
    from isaaclab.utils.math import quat_apply, quat_conjugate
    from report import make_report

    # ===== 第 4 部分：选择实验、创建结果目录 =====
    # selected 是本次运行的实验列表；all 时包含四个配置。
    selected = list(CASES.values()) if args.case == 'all' else [CASES[args.case]]
    # __file__ 是当前脚本路径；结果保存在它旁边的 results/时间戳/。
    output = args.output or Path(__file__).resolve().parent / 'results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    # ===== 第 5 部分：设置仿真世界 =====
    # SimulationContext 管理仿真步进；SimulationCfg 保存步长、设备和世界重力。
    # Z 向上，所以重力加速度写成 (0, 0, -9.81)。引擎自动施加重力。
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=args.dt, device=args.device, gravity=(0.0, 0.0, -G),
    ))
    # 创建环境光，只影响画面，不影响浮力、速度或轨迹。
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9))
    # /World/Light 是虚拟场景里的对象路径，不是 Linux 文件路径。func 执行创建。
    light_cfg.func('/World/Light', light_cfg)

    # ===== 第 6 部分：创建实验方块 =====
    # blocks 是名称到刚体对象的字典，方便后面按实验名称读取。
    blocks = {}
    for index, case in enumerate(selected):
        # 四个物体沿 X 轴排开，避免画面重叠；竖直初始高度相同。
        x = (index - (len(selected) - 1) / 2) * 0.8
        # 先写配置，再由下面的 RigidObject(cfg) 创建对象。Cfg 本身不是物体。
        cfg = RigidObjectCfg(
            # 每个方块必须有独立的场景路径，例如 /World/sink。
            prim_path=f'/World/{case.name}',
            # spawn 定义生成什么形状；CuboidCfg 是长方体，三边相等就是立方体。
            spawn=sim_utils.CuboidCfg(
                size=(SIDE, SIDE, SIDE),
                # 保留重力，关闭引擎默认线性/角阻尼，避免与手写阻力重复。
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
                ),
                # 质量取自该组配置；几何体积不变，通过质量改变浮沉关系。
                mass_props=sim_utils.MassPropertiesCfg(mass=case.mass),
                # 保留刚体碰撞形状供 PhysX 初始化；场景没有地板，方块彼此相隔较远。
                # 因此正常实验中依然不会产生接触力。
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                # RGB 颜色只用于识别实验组，不影响物理参数。
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=case.color),
            ),
            # 初始位置：X 为展示位置，Y=0，Z=1 米；默认初速度为零。
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0.0, Z0)),
        )
        # 此时创建场景对象；物理句柄需要等 sim.reset() 初始化后使用。
        blocks[case.name] = RigidObject(cfg)

    # This is an infinite, fully submerged, still-fluid approximation.
    # There is deliberately NO floor or water surface / partial immersion model.
    # ===== 第 7 部分：设置相机并初始化物理对象 =====
    # 用解析预测估计轨迹范围，只用于安排相机，绝不拿预测值替换仿真状态。
    # 模型假设无限静水、始终完全浸没。负 Z 不代表碰到海底。
    end_z = [case.expected(args.duration)[0] for case in selected] + [Z0]
    center_z = (min(end_z) + max(end_z)) / 2
    distance = max(3.0, (max(end_z) - min(end_z)) * 1.2)
    # eye 是相机位置，target 是相机看向的位置；改变相机不改变运动。
    sim.set_camera_view(eye=(distance, distance, center_z + distance * .4),
                        target=(0.0, 0.0, center_z))
    # 初始化物理仿真以及刚体句柄；先做这一步，再读写 block.data。
    print("[阶段 1/4] 场景已创建，开始初始化 PhysX", flush=True)
    sim.reset()
    print("[阶段 2/4] PhysX 初始化完成，准备写入方块初始状态", flush=True)
    for block in blocks.values():
        # 每个刚体的初始状态共 13 个数：位置3 + 四元数4 + 线速度3 + 角速度3。
        # clone() 复制一份，避免直接修改默认状态。
        state = block.data.default_root_state.clone()
        # [:, :7]：所有实例的前7列（位置和姿态）；[:, 7:]：后6列（速度）。
        block.write_root_pose_to_sim(state[:, :7])
        block.write_root_velocity_to_sim(state[:, 7:])
        # 清空刚体内部缓存/外力等状态；它不代替上面的初始位姿写入。
        block.reset()
        block.update(args.dt)

    # ===== 第 8 部分：准备记录和力的缓冲区 =====
    # 每个刚体对象这里只有一个实例、一个刚体。力的形状 (1,1,3) 对应：
    # [实例数, 刚体数, XYZ分量数]。四组实验使用四个独立对象。
    records = {case.name: [] for case in selected}
    force_buffers = {name: torch.zeros((1, 1, 3), device=sim.device) for name in blocks}
    # 本实验不施加人为力矩；所有外力都按质心处作用处理。
    torque = torch.zeros((1, 1, 3), device=sim.device)

    # 记录函数：从模拟器读取真实结果，同时计算理论预测供画虚线。
    # record 只读取状态，不控制物体，也不推进时间。
    def record(t):
        for case in selected:
            block = blocks[case.name]
            # root_pos_w 是世界坐标位置，[0,2] 表示第0个实例的Z分量。
            # .item() 将单个张量数值取出，方便写 CSV；_w 表示世界坐标。
            z = float(block.data.root_pos_w[0, 2].item())
            vz = float(block.data.root_lin_vel_w[0, 2].item())
            # 预测只用于对照；实际 z 和 vz 来自上面 block.data。
            expected_z, expected_v = case.expected(t)
            # CSV 字段：time_s 时间，z_m 高度，vz_m_s 竖直速度；
            # expected_* 是解析预测；*_N 是以牛顿为单位的力。
            # drag_at_sample_N 是当前采样速度对应的阻力，不是上一步施力记录。
            records[case.name].append({
                'time_s': t, 'z_m': z, 'vz_m_s': vz,
                'expected_z_m': expected_z, 'expected_vz_m_s': expected_v,
                'buoyancy_N': BUOYANCY, 'gravity_N': -case.mass * G,
                'thrust_N': case.thrust, 'drag_at_sample_N': -case.drag * vz,
            })

    # 保存初始状态；之后每完成一个物理步再保存一行。
    print("[阶段 3/4] 初始状态已写入，开始读取和记录", flush=True)
    record(0.0)
    print('\nFully submerged blocks; +Z upward; NO RL, NO water surface.')
    for case in selected:
        print(f'{case.name}: mass={case.mass:g} kg, buoyancy={BUOYANCY:.3f} N, '
              f'thrust={case.thrust:.3f} N, drag coefficient={case.drag:g}')
    # 向上取整得到步数，因此实际模拟时长最多比请求值多不到一个 dt。
    steps = math.ceil(args.duration / args.dt)
    completed = 0
    interrupted = False
    try:
        # ===== 第 9 部分：核心仿真循环（优先读懂这里） =====
        for step in range(steps):
            # 用户关闭窗口时停止循环，并尽量保存已有数据。
            if not simulation_app.is_running():
                interrupted = True
                break
            start = time.perf_counter()
            for case in selected:
                block = blocks[case.name]
                force = force_buffers[case.name]
                # 每步清空外力数组，再写本步的力，避免累加上一步的数值。
                force.zero_()
                # World-frame force at the center of mass; no artificial torque.
                # ① 读取当前竖直速度，计算 F外 = 浮力 + 推力 - c*v。
                # 不在这里减 m*g，因为仿真引擎已施加重力。X/Y 分量保持零。
                force[0, 0, 2] = case.external_force_z(block.data.root_lin_vel_w[0, 2])
                # Isaac Lab 2.1: the default force frame is body-local.
                # Convert the desired world force explicitly instead of relying
                # on newer API keywords. Float blocks start upright.
                # ② 本版本调用使用机体局部坐标的力：用姿态逆旋转世界坐标力。
                # force[:,0,:] 从 (1,1,3) 取成 (1,3)；unsqueeze(1) 再恢复形状。
                local_force = quat_apply(
                    quat_conjugate(block.data.root_quat_w), force[:, 0, :]
                ).unsqueeze(1)
                # ③ 把本步力和力矩设置进刚体的外力缓冲区。
                block.set_external_force_and_torque(local_force, torque)
                # ④ 将外力缓冲区提交给模拟器；仅设置缓冲区还不代表已经运动。
                block.write_data_to_sim()
            # ⑤ 推进一个 dt：引擎依据受力、质量等更新运动。所有方块共同步进。
            if step == 0:
                print("[阶段 4/4] 已提交第一步外力，开始第一次 sim.step()", flush=True)
            sim.step()
            # ⑥ 刷新刚体数据/缓存的时间状态，使后面的读取获得本步结果。
            for block in blocks.values():
                block.update(args.dt)
            completed = step + 1
            # ⑦ 记录结果；下一步再根据最新速度计算阻力，形成闭环仿真。
            record(completed * args.dt)
            # 仅窗口播放时适当等待，方便肉眼观察；不会改变物理公式或 dt。
            if not args.headless and not args.fast:
                time.sleep(max(0.0, args.dt - (time.perf_counter() - start)))
    # Ctrl+C 属于主动中断；保留已记录的数据，但不标成完整运行。
    except KeyboardInterrupt:
        interrupted = True

    # ===== 第 10 部分：保存结果，自动关闭 =====
    # summary.json 保存参数、完成状态与误差，便于之后解释和复现实验。
    summary = {
        'rho_kg_m3': RHO, 'volume_m3': VOLUME, 'dt_s': args.dt,
        'requested_duration_s': args.duration, 'completed_steps': completed,
        'interrupted': interrupted, 'cases': {},
        'assumptions': ['fully immersed', 'still infinite fluid', 'no added mass',
                        'linear Z drag', 'no collisions', 'no RL',
                        'balanced case uses constant feedforward, not feedback'],
    }
    for case in selected:
        rows = records[case.name]
        # 每个实验一个 CSV，第一行是列名；Excel、文本编辑器或 Python 都能读。
        with (output / f'{case.name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        # 统计模拟值与连续解析解的最大差距；离散积分允许小误差，不能当作严格相等。
        stats = {
            'mass_kg': case.mass, 'drag_coefficient': case.drag, 'thrust_N': case.thrust,
            'final_z_m': rows[-1]['z_m'], 'final_vz_m_s': rows[-1]['vz_m_s'],
            'max_z_error_m': max(abs(row['z_m'] - row['expected_z_m']) for row in rows),
            'max_vz_error_m_s': max(abs(row['vz_m_s'] - row['expected_vz_m_s']) for row in rows),
        }
        summary['cases'][case.name] = stats
        print(f'{case.name}: z={stats["final_z_m"]:.4f} m, '
              f'vz={stats["final_vz_m_s"]:.4f} m/s, '
              f'max position error={stats["max_z_error_m"]:.5f} m')
    # JSON 是结构化文本文件；comparison.svg 是无需额外绘图库的可缩放图。
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'\nSaved: {output.resolve()}')
    print(f'Plot: {make_report(output).resolve()}')
    print('Compare curves; finite-step integration need not exactly match the continuous solution.')
finally:
    # finally 无论正常结束还是异常退出都会执行，用于释放仿真应用资源。
    simulation_app.close()
