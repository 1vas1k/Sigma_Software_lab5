"""
ts_moving_average.py – модуль методів ковзного середнього для ЛР №5.

Містить:
- просте ковзне середнє (SMA);
- зважене ковзне середнє (WMA);
- згладжування на основі МНК (MA-LSM);
- підбір оптимального вікна k за мінімальним RMSE;
- побудову порівняльного графіка MA-моделей.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Обчислення RMSE з урахуванням NaN у згладженому ряді."""
    mask = ~np.isnan(y_pred)
    if not np.any(mask):
        return np.nan
    diff = y_true[mask] - y_pred[mask]
    return float(np.sqrt(np.mean(diff**2)))


def simple_ma(x: np.ndarray, window: int) -> np.ndarray:
    """Просте ковзне середнє."""
    s = pd.Series(x)
    return s.rolling(window=window, min_periods=window).mean().to_numpy()


def weighted_ma(x: np.ndarray, window: int) -> np.ndarray:
    """Зважене ковзне середнє (більша вага останніх спостережень)."""
    s = pd.Series(x)
    weights = np.arange(1, window + 1, dtype=float)

    def _wavg(v: np.ndarray) -> float:
        return float(np.dot(v, weights) / weights.sum())

    return s.rolling(window=window, min_periods=window).apply(_wavg, raw=True).to_numpy()


def lsm_smoothing(x: np.ndarray, window: int) -> np.ndarray:
    """
    Згладжування за допомогою локальної лінійної регресії (МНК) у ковзному вікні.
    Для кожної точки всередині вікна будується пряма y = a + bt.
    """
    n = len(x)
    idx = np.arange(n)
    out = np.full(n, np.nan, dtype=float)
    half = window // 2

    for i in range(n):
        left = max(0, i - half)
        right = min(n - 1, i + half)
        seg_idx = idx[left : right + 1]
        seg_vals = x[left : right + 1]
        if seg_vals.size < 2:
            continue
        # Лінійна регресія в сегменті
        coef = np.polyfit(seg_idx, seg_vals, deg=1)
        out[i] = coef[0] * i + coef[1]

    return out


def run_moving_average_block(series: pd.Series, plot_dir) -> dict:
    """
    Запускає повний блок ковзних середніх:
    - підбирає найкраще вікно k для SMA;
    - будує SMA, WMA, MA-LSM;
    - зберігає графік у data_plot/2_ma_variants.png;
    - повертає інформацію для консолі.
    """
    x = series.values.astype(float)
    n = len(x)

    # Кандидатні вікна (для 12 спостережень – невеликі k)
    candidate_windows = [2, 3, 4]
    best_k = None
    best_rmse = None
    best_sma = None

    for k in candidate_windows:
        sma = simple_ma(x, k)
        err = _rmse(x, sma)
        if best_rmse is None or err < best_rmse:
            best_rmse = err
            best_k = k
            best_sma = sma

    # Інші MA-моделі використовують те саме k
    wma = weighted_ma(x, best_k)
    lsm = lsm_smoothing(x, best_k)

    # Побудова графіка
    t = np.arange(1, n + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(t, x, marker="o", label="реальний ряд")
    plt.plot(t, best_sma, marker="o", label=f"SMA (k={best_k})")
    plt.plot(t, wma, marker="o", label=f"WMA (k={best_k})")
    plt.plot(t, lsm, marker="o", label=f"MA-LSM (k={best_k})")
    plt.title("Ковзні середні: SMA, WMA, MA-LSM")
    plt.xlabel("t")
    plt.ylabel("значення")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "2_ma_variants.png")
    plt.close()

    return {
        "best_window": best_k,
        "best_rmse": best_rmse,
        "sma": best_sma,
        "wma": wma,
        "lsm": lsm,
    }
