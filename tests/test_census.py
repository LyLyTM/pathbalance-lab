import unittest
from fractions import Fraction

from pathbalance_lab import census as c


class TestConcentration(unittest.TestCase):
    def test_mlp_share_factor(self):
        self.assertEqual(c.share_factor(c.MLP_SHARE_BEFORE, c.MLP_SHARE_AFTER),
                         Fraction(24, 5))  # 4,8x

    def test_residual_share_factor(self):
        self.assertEqual(c.share_factor(c.RES_SHARE_BEFORE, c.RES_SHARE_AFTER),
                         Fraction(12, 5))  # 2,4x

    def test_mlp_per_unit_uniform_after(self):
        # 2% neuron giữ 72% tải -> mỗi neuron nóng gấp 36 lần đồng đều
        self.assertEqual(c.per_unit_vs_uniform(c.MLP_SHARE_AFTER), Fraction(36))

    def test_mlp_per_unit_uniform_before(self):
        self.assertEqual(c.per_unit_vs_uniform(c.MLP_SHARE_BEFORE),
                         Fraction(15, 2))

    def test_mlp_hot_cold_before(self):
        self.assertEqual(c.hot_cold_ratio(c.MLP_SHARE_BEFORE),
                         Fraction(147, 17))

    def test_mlp_hot_cold_after(self):
        # (72/2) / (28/98) = 126 đúng
        self.assertEqual(c.hot_cold_ratio(c.MLP_SHARE_AFTER), Fraction(126))

    def test_hot_cold_growth(self):
        growth = (c.hot_cold_ratio(c.MLP_SHARE_AFTER)
                  / c.hot_cold_ratio(c.MLP_SHARE_BEFORE))
        self.assertEqual(growth, Fraction(102, 7))  # ~14,57x

    def test_residual_hot_cold_after(self):
        self.assertEqual(c.hot_cold_ratio(c.RES_SHARE_AFTER),
                         Fraction(441, 16))

    def test_cold_majority_share_after(self):
        # 98% neuron còn lại chỉ giữ 28% tải
        self.assertEqual(1 - c.MLP_SHARE_AFTER, Fraction(28, 100))


class TestSuppress(unittest.TestCase):
    def test_remaining_accuracy(self):
        self.assertEqual(c.remaining_accuracy(), Fraction(5, 109))

    def test_accuracy_drop_pp(self):
        self.assertEqual((c.ACC_BEFORE - c.ACC_AFTER) * 100,
                         Fraction(156, 5))  # 31,2 điểm

    def test_relative_drop(self):
        self.assertEqual(1 - c.remaining_accuracy(), Fraction(104, 109))


class TestGains(unittest.TestCase):
    def test_math_gain_implies_low_baseline(self):
        # +50 điểm chỉ khả thi nếu SFT gốc <= 50%
        self.assertEqual(c.max_baseline_for_gain(c.GAIN_MATH_PP), Fraction(50))

    def test_gsm8k_gain_ceiling(self):
        self.assertEqual(c.max_baseline_for_gain(c.GAIN_GSM8K_PP), Fraction(84))

    def test_gain_ratio(self):
        self.assertEqual(c.GAIN_MATH_PP / c.GAIN_GSM8K_PP, Fraction(25, 8))

    def test_grid(self):
        self.assertEqual(c.grid_cells(), 15)

    def test_sign_test_toy(self):
        self.assertEqual(c.sign_test_p_all_wins(15), Fraction(1, 32768))
        self.assertEqual(c.sign_test_p_all_wins(2), Fraction(1, 4))


if __name__ == "__main__":
    unittest.main()
