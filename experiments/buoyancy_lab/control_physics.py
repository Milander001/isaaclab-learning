"""扰动与深度控制的纯物理公式；此文件不依赖 Isaac Lab。"""
from dataclasses import dataclass
import math

from physics import BUOYANCY, CASES, G, Z0


@dataclass(frozen=True)
class ControlSettings:
    # 这里所有高度都用世界 Z 坐标，向上为正；它不是向下为正的水深。
    target_z: float = Z0
    pulse_start_s: float = 0.5
    pulse_end_s: float = 0.8
    pulse_force_N: float = 30.0    # 正数向上；相当于短时间有人向上推方块
    kp_N_per_m: float = 60.0       # 位置误差 1 m 对应 60 N 修正力
    kd_N_s_per_m: float = 25.0     # 速度 1 m/s 对应 25 N 制动力

    def validate(self, duration_s: float):
        values = (self.target_z, self.pulse_start_s, self.pulse_end_s,
                  self.pulse_force_N, self.kp_N_per_m, self.kd_N_s_per_m, duration_s)
        if not all(math.isfinite(value) for value in values):
            raise ValueError('所有时间、力和增益必须是有限数字')
        if not (0 <= self.pulse_start_s < self.pulse_end_s < duration_s):
            raise ValueError('需要满足 0 <= 扰动开始 < 扰动结束 < 仿真时长')
        if self.kp_N_per_m < 0 or self.kd_N_s_per_m < 0:
            raise ValueError('本实验只允许非负的控制增益')

    def disturbance(self, t):
        # 左闭右开：0.5 s 起有扰动，0.8 s 起恢复为零。
        return self.pulse_force_N if self.pulse_start_s <= t < self.pulse_end_s else 0.0

    def correction(self, z, vz, feedback: bool):
        if not feedback:
            return 0.0
        # PD：位置比目标高时向下推；正在上升时也向下制动。
        # 它改变的是推力，不直接修改模拟器中的位置或速度。
        return self.kp_N_per_m * (self.target_z - z) - self.kd_N_s_per_m * vz

    def external_force(self, z, vz, t, feedback: bool):
        # 两组共享同样的质量、浮力、原有线性阻力和恒定配平推力。
        # Isaac Sim 自动施加重力；此处绝不能再减去 m*g。
        base = CASES['balance']
        return (BUOYANCY + base.thrust - base.drag * vz
                + self.disturbance(t) + self.correction(z, vz, feedback))
