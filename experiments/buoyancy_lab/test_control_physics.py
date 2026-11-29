"""纯公式检查，不代替 Isaac Sim 中的扰动恢复实验。"""
import unittest
from control_physics import ControlSettings
from physics import CASES, G, Z0


class ControlPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.settings = ControlSettings()

    def test_pulse_time_window(self):
        self.assertEqual(self.settings.disturbance(.49), 0)
        self.assertEqual(self.settings.disturbance(.5), 30)
        self.assertEqual(self.settings.disturbance(.799), 30)
        self.assertEqual(self.settings.disturbance(.8), 0)

    def test_both_start_in_force_balance(self):
        for feedback in (False, True):
            force = self.settings.external_force(Z0, 0, 0, feedback)
            self.assertAlmostEqual(force, CASES['balance'].mass * G)

    def test_feedback_reacts_to_position_and_velocity(self):
        self.assertEqual(self.settings.correction(1.2, 0.0, False), 0)
        self.assertAlmostEqual(self.settings.correction(1.2, 0.0, True), -12)
        self.assertAlmostEqual(self.settings.correction(1.0, 0.2, True), -5)
        self.assertAlmostEqual(self.settings.correction(.8, -.2, True), 17)

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            self.settings.validate(.7)


if __name__ == '__main__':
    unittest.main()
