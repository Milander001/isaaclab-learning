"""Isaac Lab 2.1.1 / Isaac Sim 4.5：正浮力方块的短时扰动与 PD 恢复实验。

本文件是教学用的无强化学习刚体仿真：紫色仅用恒定配平；绿色另加 PD 反馈。
先通过 AppLauncher 启动仿真器，再导入依赖仿真器的 Isaac Lab 模块。
"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time

from isaaclab.app import AppLauncher
from control_physics import ControlSettings
from physics import CASES, G, SIDE, Z0

# ===== 1. 终端参数 =====
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--duration', type=float, default=4.0, help='仿真秒数；需要长于扰动结束时间')
parser.add_argument('--dt', type=float, default=1 / 120, help='单个物理步的秒数')
parser.add_argument('--pulse-force', type=float, default=30.0, help='短暂向上的扰动力，单位牛顿')
parser.add_argument('--kp', type=float, default=60.0, help='位置反馈增益，单位 N/m')
parser.add_argument('--kd', type=float, default=25.0, help='速度反馈增益，单位 N·s/m')
parser.add_argument('--fast', action='store_true', help='图形界面中不放慢播放速度')
AppLauncher.add_app_launcher_args(parser)  # 注册 --headless、--device 等 Isaac Lab 启动参数。
args = parser.parse_args()
if not math.isfinite(args.dt) or args.dt <= 0:
    parser.error('--dt 必须是正的有限数')
settings = ControlSettings(pulse_force_N=args.pulse_force, kp_N_per_m=args.kp, kd_N_s_per_m=args.kd)
try:
    settings.validate(args.duration)
except ValueError as error:
    parser.error(str(error))

launcher = AppLauncher(args)
simulation_app = launcher.app
try:
    # ===== 2. 启动之后才能导入仿真与张量模块 =====
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.utils.math import quat_apply, quat_conjugate
    from plot_disturbance import make_plot

    base = CASES['balance']  # 两块质量均 6.4 kg，正浮力，带相同线性阻力和恒定配平推力。
    output = Path(__file__).resolve().parent / 'results' / ('control_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)

    # ===== 3. 建立物理世界：Z 向上，重力由引擎提供 =====
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=args.dt, device=args.device, gravity=(0, 0, -G),
    ))
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9))
    light.func('/World/Light', light)

    blocks = {}
    for name, x, color in (
        ('feedforward', -0.5, (0.8, 0.3, 0.8)),  # 紫色：仅恒定配平。
        ('feedback_pd', 0.5, (0.2, 0.8, 0.4)),  # 绿色：配平 + 位置/速度反馈。
    ):
        cfg = RigidObjectCfg(
            prim_path=f'/World/{name}',  # 场景对象路径，不是文件路径。
            spawn=sim_utils.CuboidCfg(
                size=(SIDE, SIDE, SIDE),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=base.mass),
                # 保留刚体碰撞形状以正常初始化 PhysX；没有地面且两方块间隔较远。
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0, Z0)),
        )
        blocks[name] = RigidObject(cfg)

    sim.set_camera_view(eye=(3, 4, 2.5), target=(0, 0, Z0))
    print('[阶段 1/4] 场景已创建，准备初始化 PhysX', flush=True)
    sim.reset()
    print('[阶段 2/4] PhysX 已初始化', flush=True)
    for block in blocks.values():
        state = block.data.default_root_state.clone()
        block.write_root_pose_to_sim(state[:, :7])
        block.write_root_velocity_to_sim(state[:, 7:])
        block.reset()
        block.update(args.dt)

    # ===== 4. 准备数据：一块方块对应 (1,1,3) 的 XYZ 力和力矩 =====
    rows = {name: [] for name in blocks}
    forces = {name: torch.zeros((1, 1, 3), device=sim.device) for name in blocks}
    torques = torch.zeros((1, 1, 3), device=sim.device)

    def record(t):
        for name, block in blocks.items():
            z = float(block.data.root_pos_w[0, 2].item())
            vz = float(block.data.root_lin_vel_w[0, 2].item())
            rows[name].append({
                'time_s': t, 'z_m': z, 'vz_m_s': vz,
                'target_z_m': settings.target_z,
                'pulse_force_N': settings.disturbance(t),
                'control_correction_N': settings.correction(z, vz, name == 'feedback_pd'),
                'base_thrust_N': base.thrust,
            })

    record(0.0)
    print('[阶段 3/4] 初始状态已记录；两组都从 z=1 m、零速度开始', flush=True)
    print(f'质量 {base.mass:g} kg；扰动 {settings.pulse_force_N:g} N，'
          f'{settings.pulse_start_s:g}–{settings.pulse_end_s:g} s；'
          f'PD 增益 Kp={settings.kp_N_per_m:g}, Kd={settings.kd_N_s_per_m:g}', flush=True)
    completed = 0
    interrupted = False
    try:
        for step in range(math.ceil(args.duration / args.dt)):
            if not simulation_app.is_running():
                interrupted = True
                break
            started = time.perf_counter()
            t = step * args.dt
            for name, block in blocks.items():
                # ① 从仿真读取最新位置和速度。即使这两者都是零，也仍有浮力和重力。
                z = block.data.root_pos_w[0, 2]
                vz = block.data.root_lin_vel_w[0, 2]
                # ② 计算外力：浮力 + 原有配平推力 - 阻力 + 扰动 + 可选 PD 修正。
                # 重力由模拟器自动施加，不能在这里再次减去 m*g。
                forces[name].zero_()
                forces[name][0, 0, 2] = settings.external_force(z, vz, t, name == 'feedback_pd')
                # ③ 当前 API 的力按机体坐标提交；把世界竖直方向的力逆旋转过去。
                local_force = quat_apply(
                    quat_conjugate(block.data.root_quat_w), forces[name][:, 0, :]
                ).unsqueeze(1)
                block.set_external_force_and_torque(local_force, torques)
                block.write_data_to_sim()
            if step == 0:
                print('[阶段 4/4] 第一次外力已提交，开始物理步进', flush=True)
            # ④ 所有方块共同前进一个 dt；随后刷新状态并记录新位置/速度。
            sim.step()
            for block in blocks.values():
                block.update(args.dt)
            completed = step + 1
            record(completed * args.dt)
            if not args.headless and not args.fast:
                time.sleep(max(0.0, args.dt - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        interrupted = True

    # ===== 5. 保存两组 CSV、参数摘要和可直接打开的 SVG 图 =====
    summary = {
        'completed_steps': completed, 'requested_duration_s': args.duration,
        'dt_s': args.dt, 'interrupted': interrupted,
        'assumptions': ['fully immersed', 'still fluid', 'gravity handled by Isaac Sim',
                        'constant balance thrust for both blocks', 'no RL'],
        'settings': vars(settings), 'cases': {},
    }
    for name, series in rows.items():
        with (output / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(series[0]))
            writer.writeheader()
            writer.writerows(series)
        last = series[-1]
        summary['cases'][name] = {'final_z_m': last['z_m'], 'final_vz_m_s': last['vz_m_s']}
        print(f'{name}: 最终 z={last["z_m"]:.4f} m, vz={last["vz_m_s"]:.4f} m/s')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved: {output.resolve()}')
    print(f'Plot: {make_plot(output, settings.target_z).resolve()}')
finally:
    simulation_app.close()
