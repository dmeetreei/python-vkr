"""Исправленный тест 3: сравнение всех 4 фильтров без outlier rejection."""
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.mock_generator import generate_mock_data
from modules.analyzer import GnssAnalyzer

df = generate_mock_data(600)

print("ТЕСТ 3 (испр.): Сравнение 4 фильтров (600 эпох, W=20, без outlier rejection)")
print("=" * 75)

for ftype in ['moving_average', 'median', 'savgol', 'adaptive']:
    t0 = time.perf_counter()
    analyzer = GnssAnalyzer(window_size=20, filter_type=ftype,
                            outlier_method='sigma', outlier_threshold=0)
    df_p = analyzer.apply_filter(df.copy())
    stats = analyzer.calculate_statistics(df_p)
    t1 = time.perf_counter()
    n_dropped = len(df) - len(df_p)
    print(f"{ftype:20s} | t={t1-t0:.4f} с | dropped={n_dropped} | "
          f"std_filt_x={stats.get('std_filt_x',0):.3f} | "
          f"std_filt_y={stats.get('std_filt_y',0):.3f} | "
          f"std_filt_z={stats.get('std_filt_z',0):.3f} | "
          f"3D={stats.get('rms_3d_filt',0):.3f} | "
          f"улучш={stats.get('improvement_3d',0):.1f}%")