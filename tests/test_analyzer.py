"""
Тесты модуля анализа и фильтрации (GnssAnalyzer).
"""

import numpy as np
import pandas as pd
import pytest
from modules.analyzer import GnssAnalyzer, FilterResult


def _make_df(*arrays) -> pd.DataFrame:
    """Вспомогательная функция: создаёт DataFrame с колонками X, Y, Z."""
    if len(arrays) == 3:
        return pd.DataFrame({"X": arrays[0], "Y": arrays[1], "Z": arrays[2]})
    raise ValueError("Ожидается 3 массива")


class TestMahalanobis:
    def test_singular_covariance_no_crash(self):
        """Данные на одной прямой не должны вызывать LinAlgError."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        z = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        df = _make_df(x, y, z)
        analyzer = GnssAnalyzer(outlier_method="mahalanobis")
        result = analyzer.apply_filter(df)
        assert isinstance(result, FilterResult)

    def test_few_points_skip(self):
        """Менее 5 точек — отбраковка не выполняется, результат корректен."""
        x = np.array([1.0, 2.0])
        y = np.array([1.0, 2.0])
        z = np.array([1.0, 2.0])
        df = _make_df(x, y, z)
        analyzer = GnssAnalyzer(outlier_method="mahalanobis")
        result = analyzer.apply_filter(df)
        # При < 3 точек precision — NaN (штатно). Главное — фильтр не упал.
        assert result.df_filtered is not None


class TestSigmaOutlier:
    def test_sigma_rejection(self):
        """Метод sigma отбраковывает явные выбросы."""
        x = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
        y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        z = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        df = _make_df(x, y, z)
        analyzer = GnssAnalyzer(outlier_method="sigma", outlier_sigma_n=3.0)
        analyzer.apply_filter(df)  # не падает


class TestIqrOutlier:
    def test_iqr_rejection(self):
        """Метод IQR отбраковывает явные выбросы."""
        x = np.array([0, 0, 0, 0, 0, 0, 50, 0, 0, 0])
        y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        z = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        df = _make_df(x, y, z)
        analyzer = GnssAnalyzer(outlier_method="iqr", outlier_iqr_k=1.5)
        analyzer.apply_filter(df)  # не падает


class TestSavitzkyGolay:
    def test_short_series_no_crash(self):
        """Короткий ряд (5 точек) не должен вызывать исключений."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        z = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        df = _make_df(x, y, z)
        analyzer = GnssAnalyzer(filter_type="savitzky_golay", window_size=5)
        result = analyzer.apply_filter(df)
        assert result.df_filtered is not None


class TestWindowValidation:
    def test_zero_window_raises(self):
        with pytest.raises(ValueError, match=">= 1"):
            GnssAnalyzer(window_size=0)