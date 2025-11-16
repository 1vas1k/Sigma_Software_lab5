"""
ts_autoregression.py – модуль авторегресійної моделі AR для ЛР №5.

Використовується:
- для побудови моделі AR(p) за реальним рядом;
- для вибору порядку p за AIC;
- для оцінки in-sample прогнозу;
- для обчислення MAE, RMSE, R²;
- для побудови графіка з реальним рядом і AR-прогнозом.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Обчислює MAE, RMSE, MAPE, R² з урахуванням NaN."""
    mask = ~np.isnan(y_pred)
    if not np.any(mask):
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    y = y_true[mask]
    y_hat = y_pred[mask]

    mae = float(np.mean(np.abs(y - y_hat)))
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    mape = float(np.mean(np.abs((y - y_hat) / y)) * 100) if np.all(y != 0) else np.nan
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def run_ar_block(series, plot_dir, max_lag: int = 4) -> dict:
    """
    Будує AR(p) модель:
    - перебирає p від 1 до max_lag за AIC;
    - обчислює in-sample прогноз;
    - виводить метрики;
    - будує графік реального ряду та AR-прогнозу.
    """
    x = series.values.astype(float)
    n = len(x)

    best_model = None
    best_aic = None
    best_p = None

    for p in range(1, max_lag + 1):
        try:
            model = AutoReg(x, lags=p, old_names=False).fit()
        except Exception:
            continue
        aic = model.aic
        if best_aic is None or aic < best_aic:
            best_aic = aic
            best_model = model
            best_p = p

    if best_model is None:
        raise RuntimeError("Не вдалося побудувати жодної AR-моделі.")

    # fittedvalues має зсув на p точок
    fitted = np.full(n, np.nan, dtype=float)
    fv = best_model.fittedvalues
    fitted[-len(fv) :] = fv

    # метрики для in-sample прогнозу
    m = _metrics(x, fitted)

    # побудова прогнозу на майбутнє (для ілюстрації)
    horizon = n  # ще N кроків уперед
    forecast = best_model.forecast(steps=horizon)
    t_hist = np.arange(1, n + 1)
    t_fore = np.arange(n + 1, n + horizon + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(t_hist, x, marker="o", label="реальний ряд")
    plt.plot(t_hist, fitted, marker="o", label=f"AR({best_p}) in-sample")
    plt.plot(t_fore, forecast, marker="o", linestyle="--", label=f"AR({best_p}) прогноз")
    plt.title(f"AR-модель (p={best_p})")
    plt.xlabel("t")
    plt.ylabel("значення")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "3_ar_model.png")
    plt.close()

    info = {
        "order": best_p,
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "MAPE": m["MAPE"],
        "R2": m["R2"],
    }
    return info
