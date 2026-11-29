"""Experiment definitions and analytical predictions. No Isaac Lab dependency."""
# 文件职责：集中保存参数、外力公式和解析预测；不依赖 Isaac Lab。
# 想改变质量、阻力、推力，优先在本文件修改，并先预测结果。
from dataclasses import dataclass
import math

# ===== 第 1 部分：单位和公共参数 =====
# 下面依次是水密度、重力加速度大小、边长、体积、浮力、初始高度。
# 全部使用 SI 单位：米、秒、千克、牛顿；Z 向上，Z0 不是水深。
RHO = 1000.0                 # kg/m^3, assumed constant water density
G = 9.81                     # m/s^2, magnitude; world +Z is upward
SIDE = 0.2                   # m; fully submerged cube
VOLUME = SIDE ** 3           # 0.008 m^3 = 8 L
BUOYANCY = RHO * VOLUME * G   # N, upward
Z0 = 1.0                    # m, arbitrary reference height, NOT water depth


# ===== 第 2 部分：一组实验的设置表 =====
# dataclass 自动生成初始化等方法；frozen=True 禁止运行中随意改写配置字段。
@dataclass(frozen=True)
class Case:
    # name：实验名称；mass：质量kg；drag：线性阻力系数N·s/m；
    # thrust：带方向的世界Z推力N（负数向下）；color：显示颜色RGB。
    name: str
    mass: float              # kg
    drag: float              # N/(m/s), linear drag coefficient
    thrust: float            # N, world Z, signed
    color: tuple

    # property 让调用者用 case.net_constant_force 读取这个计算结果。
    # 此处包含重力，用于理论分析，不是直接提交给仿真器的外力。
    @property
    def net_constant_force(self):
        return BUOYANCY + self.thrust - self.mass * G

    # ===== 第 3 部分：实际提交给仿真器的外力 =====
    # F外 = 浮力 + 恒定推力 - 阻力系数*速度。重力由模拟器负责。
    def external_force_z(self, velocity_z):
        # Gravity is already applied by Isaac Sim. Do NOT subtract m*g here.
        return BUOYANCY + self.thrust - self.drag * velocity_z

    # ===== 第 4 部分：解析预测（画虚线和检查用） =====
    # 这是解微分方程 m*dv/dt = 常力 - c*v；它不控制仿真方块。
    def expected(self, t):
        """Continuous solution for z(0)=Z0 and v(0)=0, infinite still fluid."""
        # 无阻力时是匀加速运动：z=z0+a*t²/2，v=a*t。
        acceleration = self.net_constant_force / self.mass
        if self.drag == 0:
            return Z0 + 0.5 * acceleration * t * t, acceleration * t
        # 有线性阻力时：时间常数tau=m/c，终端速度v∞=常力/c。
        tau = self.mass / self.drag
        terminal_v = self.net_constant_force / self.drag
        # expm1(x)=exp(x)-1，在t很小时比直接做相减更稳定。
        # 这里计算 1-exp(-t/tau)。
        one_minus_exp = -math.expm1(-t / tau)
        return (Z0 + terminal_v * (t - tau * one_minus_exp),
                terminal_v * one_minus_exp)


# ===== 第 5 部分：四组对照（主要可修改区） =====
# 参数顺序：名称、质量、阻力系数、推力、RGB颜色。
# sink 下沉；rise 无阻力上浮；drag 有阻力上浮；balance 恒定推力配平。
# balance 的推力为 m*g-F浮；只抵消正浮力，不包含位置反馈。
CASES = {
    'sink': Case('sink', 9.6, 0.0, 0.0, (0.2, 0.5, 1.0)),
    'rise': Case('rise', 6.4, 0.0, 0.0, (1.0, 0.5, 0.1)),
    'drag': Case('drag', 6.4, 32.0, 0.0, (0.2, 0.8, 0.4)),
    'balance': Case('balance', 6.4, 32.0,
                    6.4 * G - BUOYANCY, (0.8, 0.3, 0.8)),
}
