"""Physics invariants independent of Isaac Sim, not GPU integration tests."""
# 文件职责：只验证纯Python物理公式，不需要GPU或Isaac Lab。
# 通过这些测试不代表仿真已经跑通；它们只能检查公式和符号。
import unittest
from physics import BUOYANCY, CASES, G, Z0


# unittest 是Python自带测试工具；test_开头的方法会自动被测试运行器执行。
class PhysicsTests(unittest.TestCase):
    # 检查浮力大小、上下浮趋势和恒定推力配平；特别检查不重复加入重力。
    def test_force_budget(self):
        self.assertAlmostEqual(BUOYANCY, 78.48)
        self.assertLess(CASES['sink'].net_constant_force, 0)
        self.assertGreater(CASES['rise'].net_constant_force, 0)
        self.assertAlmostEqual(CASES['balance'].net_constant_force, 0)
        # Passed force must exclude gravity; the simulator supplies it.
        case = CASES['balance']
        self.assertAlmostEqual(case.external_force_z(0), case.mass * G)

    # 检查解析解的初始条件，以及平衡组能否保持高度和零速度。
    def test_zero_initial_state_and_equilibrium(self):
        for case in CASES.values():
            self.assertEqual(case.expected(0), (Z0, 0))
        z, v = CASES['balance'].expected(10)
        self.assertAlmostEqual(z, Z0)
        self.assertAlmostEqual(v, 0)

    # 检查阻力组终端速度，以及阻力是否始终反对运动方向。
    def test_terminal_speed_and_drag_direction(self):
        case = CASES['drag']
        _, velocity = case.expected(10)
        self.assertAlmostEqual(velocity, .4905)
        self.assertLess(case.external_force_z(1), case.external_force_z(0))
        self.assertGreater(case.external_force_z(-1), case.external_force_z(0))

    # 用中心差分近似求导：位置导数应为速度，速度导数应符合受力方程。
    def test_analytical_solution_satisfies_motion_equation(self):
        # h是求导使用的小时间间隔，不是Isaac Sim物理步长。
        h = 1e-5
        for case in CASES.values():
            for t in (.1, .5, 2):
                z0, v0 = case.expected(t - h)
                z1, v1 = case.expected(t + h)
                _, v = case.expected(t)
                self.assertAlmostEqual((z1 - z0) / (2*h), v, places=6)
                expected_a = (case.external_force_z(v) - case.mass*G) / case.mass
                self.assertAlmostEqual((v1 - v0) / (2*h), expected_a, places=6)


# 直接运行该文件会执行所有测试；失败时会指出对应断言。
if __name__ == '__main__':
    unittest.main()
