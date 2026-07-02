"""Бенчмарк: замеры производительности для исследовательского раздела.
Каждый замер выполняется N=100 раз, первый прогон отбрасывается
(прогрев кэша интерпретатора Python), итоговое время — медиана
оставшихся 99 замеров.

ИСПРАВЛЕНИЯ (рефакторинг):
  - Устранён классический баг замыкания (closure-over-loop-variable):
    параметры фильтра теперь захватываются по значению через default-аргумент
    def run(ftype=ftype, ...).
  - test_snr_impact: обёрнут в _benchmark (100 прогонов с медианой),
    а не однократный замер.
  - Все тесты убрали iterrows, используют векторизованные операции.
"""
import time
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

from modules.mock_generator import generate_mock_data
from modules.analyzer import GnssAnalyzer

# Референсные координаты (Москва, ECEF)
_TRUE_XYZ = (2849454.0, 2199123.0, 5249678.0)


def _benchmark(func, n_runs=100):
    """Многократный замер с отбрасыванием первого прогона и медианой."""
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        result = func()
        t1 = time.perf_counter()
        if i > 0:  # первый прогон — прогрев кэша, отбрасывается
            times.append(t1 - t0)
    return float(np.median(times)), result


def test_varying_epochs():
    sizes = [500, 1000, 2000, 5000, 10000]
    print("=" * 70)
    print("ТЕСТ 1: Зависимость времени от числа эпох (скользящее среднее, W=20)")
    print("=" * 70)
    for n in sizes:
        df = generate_mock_data(num_epochs=n, seed=42)
        # Баг замыкания устранён: захват по значению через default-аргумент
        def run(n=n, df=df):
            analyzer = GnssAnalyzer(window_size=20, filter_type='moving_average',
                                    outlier_method='sigma', outlier_threshold=3.0,
                                    true_xyz=_TRUE_XYZ)
            df_p = analyzer.apply_filter(df.copy())
            return analyzer.calculate_statistics(df_p)
        t_med, stats = _benchmark(run)
        print(f"n={n:5d}  |  t={t_med:.4f} с  |  σ_raw={stats.get('std_raw_x',0):.3f} м  |  σ_filt={stats.get('std_filt_x',0):.3f} м  |  изм={stats.get('change_pct_x',0):.1f}%")


def test_varying_window():
    df = generate_mock_data(num_epochs=2000, seed=42)
    windows = [3, 5, 10, 20, 30, 50, 100]
    print("\n" + "=" * 70)
    print("ТЕСТ 2: Зависимость времени от размера окна (2000 эпох)")
    print("=" * 70)
    for w in windows:
        def run(w=w, df=df):
            analyzer = GnssAnalyzer(window_size=w, filter_type='moving_average',
                                    outlier_method='sigma', outlier_threshold=3.0)
            df_p = analyzer.apply_filter(df.copy())
            return analyzer.calculate_statistics(df_p)
        t_med, stats = _benchmark(run)
        print(f"w={w:3d}  |  t={t_med:.4f} с  |  σ_filt={stats.get('std_filt_x',0):.3f} м  |  изм={stats.get('change_pct_x',0):.1f}%")


def test_filter_comparison():
    df = generate_mock_data(num_epochs=1000, seed=42)
    print("\n" + "=" * 70)
    print("ТЕСТ 3: Сравнение 4 фильтров (1000 эпох, W=20, без отбраковки выбросов)")
    print("=" * 70)
    for ftype in ['moving_average', 'median', 'savgol', 'adaptive']:
        # ИСПРАВЛЕНИЕ: баг замыкания — ftype захватывается по значению
        def run(ftype=ftype, df=df):
            analyzer = GnssAnalyzer(window_size=20, filter_type=ftype,
                                    outlier_method=None, outlier_threshold=0,
                                    true_xyz=_TRUE_XYZ)
            df_p = analyzer.apply_filter(df.copy())
            return analyzer.calculate_statistics(df_p)
        t_med, stats = _benchmark(run)
        print(f"{ftype:20s} | t={t_med:.4f} с"
              f" | σ_filt_x={stats.get('std_filt_x',0):.3f}"
              f" | σ_filt_y={stats.get('std_filt_y',0):.3f}"
              f" | σ_filt_z={stats.get('std_filt_z',0):.3f}"
              f" | 3D_filt={stats.get('rms_3d_filt',0):.3f}"
              f" | изм_3d={stats.get('change_pct_3d',0):.1f}%")


def test_snr_impact():
    import pandas as pd
    from datetime import datetime, timedelta
    print("\n" + "=" * 70)
    print("ТЕСТ 4: Влияние числа спутников на точность")
    print("=" * 70)
    true_xyz = (2849454.0, 2199123.0, 5249678.0)

    for nsat in [4, 6, 8, 10, 14, 18]:
        # ИСПРАВЛЕНИЕ: 100 прогонов с медианой вместо однократного замера
        def run(nsat=nsat, true_xyz=true_xyz):
            t0_dt = datetime.now()
            data = []
            for i in range(500):
                t = t0_dt + timedelta(seconds=i)
                sigma = 8.0 / np.sqrt(max(1, nsat))
                data.append({
                    'time': t,
                    'X_raw': true_xyz[0] + np.random.normal(0, sigma) + np.sin(i/50)*1.5,
                    'Y_raw': true_xyz[1] + np.random.normal(0, sigma) + np.sin(i/50)*1.5,
                    'Z_raw': true_xyz[2] + np.random.normal(0, sigma*1.5) + np.sin(i/50)*1.5,
                    'sat_count': nsat,
                })
            df = pd.DataFrame(data)
            analyzer = GnssAnalyzer(window_size=20, filter_type='moving_average',
                                    true_xyz=true_xyz)
            df_p = analyzer.apply_filter(df)
            return analyzer.calculate_statistics(df_p)

        t_med, stats = _benchmark(run)
        print(f"nsat={nsat:2d} | t={t_med:.4f} с"
              f" | σ_raw_x={stats.get('std_raw_x',0):.3f} м"
              f" | σ_filt_x={stats.get('std_filt_x',0):.3f} м"
              f" | 3D_raw={stats.get('rms_3d_raw',0):.3f} м"
              f" | 3D_filt={stats.get('rms_3d_filt',0):.3f} м")


if __name__ == '__main__':
    test_varying_epochs()
    test_varying_window()
    test_filter_comparison()
    test_snr_impact()
    print("\n[DONE] Все тесты завершены (N=100 прогонов, медиана).")