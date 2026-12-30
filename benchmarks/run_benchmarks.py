"""In các bảng kiểm chứng từ số liệu abstract (Fraction chính xác)."""
from fractions import Fraction

from pathbalance_lab import census as c


def fmt(fr: Fraction) -> str:
    return f"{fr} (~{float(fr):.4g})"


def main() -> None:
    print("== Bảng 1: tập trung tải top 2% ==")
    for name, before, after in [
        ("MLP neuron", c.MLP_SHARE_BEFORE, c.MLP_SHARE_AFTER),
        ("Residual dim", c.RES_SHARE_BEFORE, c.RES_SHARE_AFTER),
    ]:
        print(f"{name}: {before} -> {after}, hệ số {fmt(c.share_factor(before, after))}, "
              f"mỗi đơn vị nóng/đồng đều {fmt(c.per_unit_vs_uniform(before))} -> "
              f"{fmt(c.per_unit_vs_uniform(after))}, nóng/lạnh "
              f"{fmt(c.hot_cold_ratio(before))} -> {fmt(c.hot_cold_ratio(after))}")

    print("\n== Bảng 2: suppress train-hot MLP ==")
    print(f"accuracy {c.ACC_BEFORE} -> {c.ACC_AFTER}, còn lại "
          f"{fmt(c.remaining_accuracy())} của ban đầu, mất "
          f"{fmt(1 - c.remaining_accuracy())} tương đối")

    print("\n== Bảng 3: trần baseline hàm ý từ 'up to' ==")
    for name, gain in [("GSM8K", c.GAIN_GSM8K_PP), ("MATH", c.GAIN_MATH_PP)]:
        print(f"{name}: +{gain} điểm => SFT gốc <= {c.max_baseline_for_gain(gain)}% "
              f"ở ô đạt max; lưới {c.N_BENCHMARKS}x{c.N_MODELS}={c.grid_cells()} ô, "
              f"chỉ max được nêu")


if __name__ == "__main__":
    main()
