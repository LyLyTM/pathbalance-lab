"""Kiểm chứng số học chính xác các con số trong abstract PathBalance.

Nguồn: arXiv:2612.44529, "PathBalance: Diagnosing Path-Load Imbalance in
Dense Language Models" (Dushyant Singh Chauhan, Nils Lukas; nộp
28/12/2026). Chỉ đọc abstract; không tái lập thí nghiệm gốc. Mọi tỉ lệ
dùng Fraction để không có sai số làm tròn ẩn.
"""
from fractions import Fraction

# --- Số liệu abstract công bố ---
TOP_FRACTION = Fraction(2, 100)        # top 2% đơn vị
MLP_SHARE_BEFORE = Fraction(15, 100)   # top 2% MLP neuron, trước
MLP_SHARE_AFTER = Fraction(72, 100)    # ... sau best checkpoint
RES_SHARE_BEFORE = Fraction(15, 100)   # top 2% chiều residual, trước
RES_SHARE_AFTER = Fraction(36, 100)    # ... sau
ACC_BEFORE = Fraction(327, 1000)       # suppress train-hot: 32,7%
ACC_AFTER = Fraction(15, 1000)         # -> 1,5%
GAIN_GSM8K_PP = Fraction(16)           # "up to 16 percentage points"
GAIN_MATH_PP = Fraction(50)            # "50 on MATH"
N_BENCHMARKS = 3
N_MODELS = 5


def share_factor(before: Fraction, after: Fraction) -> Fraction:
    """Hệ số nhân của thị phần tải."""
    return after / before


def per_unit_vs_uniform(share: Fraction, frac: Fraction = TOP_FRACTION) -> Fraction:
    """Tải mỗi đơn vị trong nhóm nóng so với mức đồng đều (=1)."""
    return share / frac


def hot_cold_ratio(share: Fraction, frac: Fraction = TOP_FRACTION) -> Fraction:
    """Tải mỗi đơn vị nóng chia tải mỗi đơn vị lạnh (phần còn lại)."""
    hot = share / frac
    cold = (1 - share) / (1 - frac)
    return hot / cold


def remaining_accuracy() -> Fraction:
    """Phần accuracy còn lại sau suppress, so với trước."""
    return ACC_AFTER / ACC_BEFORE


def max_baseline_for_gain(gain_pp: Fraction) -> Fraction:
    """Trần accuracy SFT (phần trăm) để còn chỗ tăng `gain_pp` điểm."""
    return Fraction(100) - gain_pp


def grid_cells() -> int:
    """Số ô benchmark x model mà abstract chạm tới."""
    return N_BENCHMARKS * N_MODELS


def sign_test_p_all_wins(n: int) -> Fraction:
    """Đồ chơi: xác suất n/n thắng nếu mỗi ô là tung đồng xu công bằng."""
    return Fraction(1, 2) ** n
