"""
ts_arima_model.py – модуль ARMA/ARIMA-моделей для ЛР №5.

Реалізує:
- підбір ARMA(p,q) з d=0 за AIC;
- підбір ARIMA(p,d,q) за AIC;
- обчислення in-sample метрик MAE, RMSE, MAPE, R²;
- побудову графіка ARMA in-sample + короткий прогноз;
- екстраполяцію ARIMA на горизонти 0.5N, 1.0N, 1.5N, 2.0N;
- збереження 4 окремих графіків для кожного горизонту.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA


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


def _fit_best_arma(x: np.ndarray, p_range=(0, 2), q_range=(0, 2)):
    """Підбір ARMA(p,q) (d=0) за AIC."""
    best_aic = None
    best_order = None
    best_model = None

    for p in range(p_range[0], p_range[1] + 1):
        for q in range(q_range[0], q_range[1] + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(x, order=(p, 0, q)).fit()
            except Exception:
                continue
            aic = model.aic
            if best_aic is None or aic < best_aic:
                best_aic = aic
                best_order = (p, 0, q)
                best_model = model

    if best_model is None:
        raise RuntimeError("Не вдалося підібрати ARMA-модель.")
    return best_model, best_order


def _fit_best_arima(x: np.ndarray, p_vals, d_vals, q_vals):
    """Підбір ARIMA(p,d,q) за AIC."""
    best_aic = None
    best_order = None
    best_model = None

    for p in p_vals:
        for d in d_vals:
            for q in q_vals:
                if p == 0 and d == 0 and q == 0:
                    continue
                try:
                    model = ARIMA(x, order=(p, d, q)).fit()
                except Exception:
                    continue
                aic = model.aic
                if best_aic is None or aic < best_aic:
                    best_aic = aic
                    best_order = (p, d, q)
                    best_model = model

    if best_model is None:
        raise RuntimeError("Не вдалося підібрати ARIMA-модель.")
    return best_model, best_order


def run_arma_arima_block(series, plot_dir, horizons) -> dict:
    """
    Запускає блок ARMA + ARIMA:
    - підбирає ARMA(p,q) та ARIMA(p,d,q) за AIC;
    - обчислює in-sample метрики;
    - будує графік ARMA (4_arma_model.png);
    - будує 4 графіки ARIMA для різних горизонтів екстраполяції.
    """
    x = series.values.astype(float)
    n = len(x)
    t_hist = np.arange(1, n + 1)

    # ---------- ARMA ----------
    arma_model, arma_order = _fit_best_arma(x, p_range=(0, 2), q_range=(0, 2))
    arma_fitted = arma_model.fittedvalues
    arma_pred = np.full(n, np.nan, dtype=float)
    arma_pred[-len(arma_fitted) :] = arma_fitted
    arma_m = _metrics(x, arma_pred)

    # короткий прогноз ARMA на ще N кроків
    arma_forecast = arma_model.forecast(steps=n)
    t_fore_arma = np.arange(n + 1, n + n + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(t_hist, x, marker="o", label="реальний ряд")
    plt.plot(t_hist, arma_pred, marker="o", label=f"ARMA{arma_order} in-sample")
    plt.plot(t_fore_arma, arma_forecast, marker="o", linestyle="--", label="ARMA прогноз")
    plt.title(f"ARMA-модель {arma_order}")
    plt.xlabel("t")
    plt.ylabel("значення")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "4_arma_model.png")
    plt.close()

    # ---------- ARIMA ----------
    arima_model, arima_order = _fit_best_arima(x, p_vals=[0, 1, 2], d_vals=[0, 1], q_vals=[0, 1, 2])
    arima_fitted = arima_model.fittedvalues
    arima_pred = np.full(n, np.nan, dtype=float)
    arima_pred[-len(arima_fitted) :] = arima_fitted
    arima_m = _metrics(x, arima_pred)

    # окрема оцінка MAPE та ін. вже є в arima_m

    # екстраполяція на вказані горизонти
    for H in horizons:
        forecast = arima_model.forecast(steps=H)
        t_fore = np.arange(n + 1, n + H + 1)

        plt.figure(figsize=(8, 4))
        plt.plot(t_hist, x, marker="o", label="реальний ряд")
        plt.plot(t_hist, arima_pred, marker="o", label=f"ARIMA{arima_order} in-sample")
        plt.plot(t_fore, forecast, marker="o", linestyle="--", label=f"ARIMA прогноз (H={H})")
        plt.title(f"ARIMA-модель {arima_order}, горизонт {H} кроків")
        plt.xlabel("t")
        plt.ylabel("значення")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        # ім'я файлу відповідно до частки N
        if H == int(0.5 * n):
            fname = "5_arima_0_5N.png"
        elif H == int(1.0 * n):
            fname = "6_arima_1_0N.png"
        elif H == int(1.5 * n):
            fname = "7_arima_1_5N.png"
        elif H == int(2.0 * n):
            fname = "8_arima_2_0N.png"
        else:
            fname = f"arima_H_{H}.png"

        plt.savefig(plot_dir / fname)
        plt.close()

    info = {
        "arma": {
            "order": arma_order,
            "MAE": arma_m["MAE"],
            "RMSE": arma_m["RMSE"],
            "MAPE": arma_m["MAPE"],
            "R2": arma_m["R2"],
        },
        "arima": {
            "order": arima_order,
            "MAE": arima_m["MAE"],
            "RMSE": arima_m["RMSE"],
            "MAPE": arima_m["MAPE"],
            "R2": arima_m["R2"],
        },
    }
    return info
