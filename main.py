"""
main.py – головний сценарій ЛР №5 (ІО-25, Льоскін Іван).

Виконує:
- зчитує реальний ряд заробітних плат з data/minfin_2020.csv;
- формує одномірний часовий ряд X_t;
- будує базовий графік реальних даних;
- запускає модуль ковзних середніх (SMA, WMA, MA-LSM);
- запускає авторегресійну модель AR;
- запускає модулі ARMA та ARIMA з екстраполяцією на кілька горизонтів;
- виводить метрики MAE, RMSE, MAPE, R² у консоль;
- зберігає всі графіки у каталог data_plot/.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

from ts_moving_average import run_moving_average_block
from ts_autoregression import run_ar_block
from ts_arima_model import run_arma_arima_block


# ------------------------ службові функції ------------------------


def ensure_dirs(root: Path) -> tuple[Path, Path]:
    """Перевіряє наявність папок data/ та data_plot/, створює за потреби."""
    data_dir = root / "data"
    plot_dir = root / "data_plot"
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    return data_dir, plot_dir


def load_minfin_2020(data_dir: Path) -> pd.Series:
    """
    Зчитує CSV з даними Minfin за 2020 рік.
    Обирається рядок 'Україна', формується одномірний ряд по місяцях.
    """
    csv_path = data_dir / "minfin_2020.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Не знайдено файл {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")

    # Перший стовпець – назва регіону (заголовок '2020' у файлі)
    region_col = df.columns[0]
    row_ukr = df[df[region_col] == "Україна"]
    if row_ukr.empty:
        raise ValueError("У файлі minfin_2020.csv не знайдено рядок 'Україна'.")

    # Всі місячні значення, окрім назви регіону
    values = row_ukr.iloc[0, 1:].astype(float).values
    s = pd.Series(values, index=np.arange(1, len(values) + 1), name="salary_2020")
    return s


def basic_stats(x: pd.Series) -> dict:
    """Обчислює базові статистичні характеристики ряду."""
    return {
        "mean": x.mean(),
        "var": x.var(ddof=1),
        "std": x.std(ddof=1),
    }


def adf_test(x: pd.Series) -> dict:
    """Виконує ADF-тест на стаціонарність і повертає p-value."""
    stat, p_value, *_ = adfuller(x.values)
    return {"stat": stat, "p_value": p_value}


# ------------------------ основний сценарій ------------------------


def main():
    root = Path(__file__).resolve().parent
    data_dir, plot_dir = ensure_dirs(root)

    print("=== ЛАБОРАТОРНА РОБОТА №5 (ІО-25, Льоскін Іван) ===")

    # 1. Зчитування реального ряду
    series = load_minfin_2020(data_dir)
    n = len(series)
    print(f"[INFO] Завантажено {n} спостережень із minfin_2020.csv.")

    # 2. Базові статистики та ADF-тест
    stats = basic_stats(series)
    print(f"[STATS] mean = {stats['mean']:.3f}, var = {stats['var']:.3f}, std = {stats['std']:.3f}")

    adf_res = adf_test(series)
    print(f"[ADF] statistic = {adf_res['stat']:.4f}, p-value = {adf_res['p_value']:.6f}")

    # 3. Базовий графік реального ряду
    plt.figure(figsize=(8, 4))
    plt.plot(series.index, series.values, marker="o")
    plt.title("Реальний часовий ряд (minfin_2020)")
    plt.xlabel("t (місяць)")
    plt.ylabel("середня зарплата, грн")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_dir / "1_raw_series.png")
    plt.close()

    # 4. Ковзні середні (SMA, WMA, MA-LSM, підбір вікна)
    ma_info = run_moving_average_block(series, plot_dir)

    # 5. Авторегресійна модель AR
    ar_info = run_ar_block(series, plot_dir)

    # 6. ARMA та ARIMA з екстраполяцією
    horizons = [
        int(0.5 * n),
        int(1.0 * n),
        int(1.5 * n),
        int(2.0 * n),
    ]
    arma_arima_info = run_arma_arima_block(series, plot_dir, horizons=horizons)

    print("\n=== ПІДСУМКИ МОДЕЛЕЙ ===")
    print(f"[MA] Найкраще вікно k = {ma_info['best_window']}, RMSE = {ma_info['best_rmse']:.3f}")
    print(f"[AR] MAE = {ar_info['MAE']:.3f}, RMSE = {ar_info['RMSE']:.3f}, R² = {ar_info['R2']:.3f}")
    print(
        f"[ARMA] MAE = {arma_arima_info['arma']['MAE']:.3f}, "
        f"RMSE = {arma_arima_info['arma']['RMSE']:.3f}, R² = {arma_arima_info['arma']['R2']:.3f}"
    )
    print(
        f"[ARIMA] MAE = {arma_arima_info['arima']['MAE']:.3f}, "
        f"RMSE = {arma_arima_info['arima']['RMSE']:.3f}, "
        f"MAPE = {arma_arima_info['arima']['MAPE']:.2f}%, "
        f"R² = {arma_arima_info['arima']['R2']:.3f}"
    )

    print("\n[FINISH] Усі графіки збережено у data_plot/, результати виведено у консоль.")
    print("Готово.")


if __name__ == "__main__":
    main()
