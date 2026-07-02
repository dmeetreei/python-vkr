"""
Модуль анализа и фильтрации координатных рядов ГНСС.

Реализует:
  - Четыре алгоритма цифровой фильтрации:
      * Скользящее среднее (moving average)
      * Медианный фильтр
      * Фильтр Савицкого–Голея (Savitzky–Golay, polyorder=3)
      * Адаптивный фильтр (ширина окна ∝ 1/n_sat)
  - Отбраковку выбросов:
      * Расстояние Махаланобиса (χ²-критерий)
      * Метод трёх сигм (sigma)
      * Метод межквартильного размаха (IQR)
  - Расчёт статистик: precision (относительно среднего) и accuracy
    (относительно независимых референсных координат)

Все фильтры используют pandas/numpy. Адаптивный фильтр использует
цикл по эпохам (документировано в РПЗ).
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import chi2

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Результат применения одного фильтра."""
    name: str
    df_filtered: pd.DataFrame
    sigma_x: float
    sigma_y: float
    sigma_z: float
    precision_rms_3d: float   # СКО относительно среднего (precision)
    accuracy_rms_3d: float    # 3D СКО относительно референса (accuracy), NaN если нет референса
    time_sec: float
    reduction_pct: float      # (1 − precision_filt / precision_raw) × 100%


class GnssAnalyzer:
    """
    Анализ и фильтрация координатных рядов ГНСС.

    Parameters
    ----------
    filter_type : str
        Тип фильтра: 'moving_average', 'median', 'savitzky_golay', 'adaptive'.
    window_size : int
        Размер окна фильтра, эпох (должен быть >= 1).
    outlier_method : str or None
        Метод отбраковки выбросов: 'mahalanobis', 'sigma', 'iqr', None.
    outlier_chi2_threshold : float
        Порог χ² для отбраковки по Махаланобису (по умолчанию 13.8 ≈ 99.7% для 3 ст. св.).
    outlier_sigma_n : float
        Число сигм для метода sigma (по умолчанию 3.0).
    outlier_iqr_k : float
        Множитель IQR для метода iqr (по умолчанию 1.5).
    true_xyz : tuple or None
        Референсные координаты (ECEF, м) для расчёта accuracy.
        Если None — accuracy не вычисляется, доступна только precision.
    """

    FILTER_TYPES = frozenset({
        "moving_average", "median", "savitzky_golay", "adaptive",
    })
    OUTLIER_METHODS = frozenset({"mahalanobis", "sigma", "iqr", None})

    def __init__(
        self,
        filter_type: str = "moving_average",
        window_size: int = 20,
        outlier_method: Optional[str] = None,
        outlier_chi2_threshold: float = 13.8,
        outlier_sigma_n: float = 3.0,
        outlier_iqr_k: float = 1.5,
        true_xyz: Optional[tuple[float, float, float]] = None,
    ):
        if filter_type not in self.FILTER_TYPES:
            raise ValueError(
                f"Неизвестный тип фильтра: {filter_type!r}. "
                f"Допустимые: {sorted(self.FILTER_TYPES)}"
            )
        if outlier_method not in self.OUTLIER_METHODS:
            raise ValueError(
                f"Неизвестный метод отбраковки: {outlier_method!r}. "
                f"Допустимые: {sorted(self.OUTLIER_METHODS)}"
            )
        if window_size < 1:
            raise ValueError(
                f"Размер окна фильтра должен быть >= 1, получено {window_size}"
            )

        self.filter_type = filter_type
        self.window_size = window_size
        self.outlier_method = outlier_method
        self.outlier_chi2_threshold = outlier_chi2_threshold
        self.outlier_sigma_n = outlier_sigma_n
        self.outlier_iqr_k = outlier_iqr_k
        self.true_xyz = true_xyz
        self._initial_true_xyz = true_xyz  # сохраняем для compare_all_filters

    def apply_filter(
        self, df: pd.DataFrame
    ) -> FilterResult:
        """
        Применяет фильтрацию к координатному ряду.

        Пайплайн:
          1. Отбраковка выбросов (если outlier_method задан)
          2. Фильтрация выбранным алгоритмом
          3. Расчёт статистик

        Parameters
        ----------
        df : pd.DataFrame
            Колонки: X (или X_raw), Y (или Y_raw), Z (или Z_raw).

        Returns
        -------
        FilterResult
        """
        import time

        coord_cols = GnssAnalyzer.resolve_columns(df)
        if len(coord_cols) < 3:
            raise ValueError(
                f"Не найдены координатные колонки в DataFrame. "
                f"Ожидаются X/X_raw, Y/Y_raw, Z/Z_raw. "
                f"Доступные колонки: {list(df.columns)}"
            )

        t0 = time.perf_counter()

        # 1. Отбраковка выбросов
        if self.outlier_method == "mahalanobis":
            df_clean = self._reject_outliers_mahalanobis(df.copy(), coord_cols)
        elif self.outlier_method == "sigma":
            df_clean = self._reject_outliers_sigma(df.copy(), coord_cols)
        elif self.outlier_method == "iqr":
            df_clean = self._reject_outliers_iqr(df.copy(), coord_cols)
        else:
            df_clean = df.copy()

        # Статистика исходного ряда (после отбраковки)
        raw_vals = df_clean[coord_cols].to_numpy()
        raw_vals = raw_vals[~np.isnan(raw_vals).any(axis=1)]

        if len(raw_vals) < 3:
            logger.warning("Недостаточно точек после отбраковки выбросов (< 3)")
            return FilterResult(
                name=self.filter_type,
                df_filtered=df_clean,
                sigma_x=np.nan, sigma_y=np.nan, sigma_z=np.nan,
                precision_rms_3d=np.nan,
                accuracy_rms_3d=np.nan,
                time_sec=time.perf_counter() - t0,
                reduction_pct=0.0,
            )

        raw_center = raw_vals.mean(axis=0)
        raw_diffs = raw_vals - raw_center
        raw_var = (raw_diffs ** 2).sum(axis=0) / (len(raw_vals) - 1)
        raw_sigma = np.sqrt(raw_var)
        raw_precision_rms = np.sqrt(np.mean(np.sum(raw_diffs ** 2, axis=1)))

        # 2. Фильтрация
        df_filt = self._apply_filter_algorithm(df_clean, coord_cols)

        # 3. Статистика отфильтрованного ряда
        filt_vals = df_filt[coord_cols].to_numpy()
        filt_vals = filt_vals[~np.isnan(filt_vals).any(axis=1)]

        if len(filt_vals) < 3:
            return FilterResult(
                name=self.filter_type,
                df_filtered=df_filt,
                sigma_x=np.nan, sigma_y=np.nan, sigma_z=np.nan,
                precision_rms_3d=np.nan,
                accuracy_rms_3d=np.nan,
                time_sec=time.perf_counter() - t0,
                reduction_pct=0.0,
            )

        filt_center = filt_vals.mean(axis=0)
        filt_diffs = filt_vals - filt_center
        filt_var = (filt_diffs ** 2).sum(axis=0) / (len(filt_vals) - 1)
        filt_sigma = np.sqrt(filt_var)

        # Precision: 3D RMS относительно среднего (кучность)
        precision_rms = np.sqrt(np.mean(np.sum(filt_diffs ** 2, axis=1)))

        # Accuracy: 3D RMS относительно референса (если задан)
        if self.true_xyz is not None:
            true = np.array(self.true_xyz)
            acc_diffs = filt_vals - true
            accuracy_rms = np.sqrt(np.mean(np.sum(acc_diffs ** 2, axis=1)))
        else:
            accuracy_rms = np.nan

        # Снижение разброса относительно исходного ряда
        if raw_precision_rms > 1e-12:
            reduction_pct = max(0.0, (1.0 - precision_rms / raw_precision_rms) * 100.0)
        else:
            reduction_pct = 0.0

        elapsed = time.perf_counter() - t0

        return FilterResult(
            name=self.filter_type,
            df_filtered=df_filt,
            sigma_x=float(filt_sigma[0]),
            sigma_y=float(filt_sigma[1]),
            sigma_z=float(filt_sigma[2]),
            precision_rms_3d=float(precision_rms),
            accuracy_rms_3d=float(accuracy_rms),
            time_sec=elapsed,
            reduction_pct=float(reduction_pct),
        )

    def compare_all_filters(
        self, df: pd.DataFrame
    ) -> dict[str, FilterResult]:
        """
        Применяет все 4 фильтра к одному набору данных и возвращает
        словарь {имя_фильтра: FilterResult}.

        Каждый фильтр выполняется в собственном экземпляре GnssAnalyzer,
        что исключает побочные эффекты на состояние текущего объекта.
        """
        results = {}
        for ftype in sorted(self.FILTER_TYPES):
            analyzer = GnssAnalyzer(
                filter_type=ftype,
                window_size=self.window_size,
                outlier_method=self.outlier_method,
                outlier_chi2_threshold=self.outlier_chi2_threshold,
                true_xyz=self.true_xyz,
            )
            results[ftype] = analyzer.apply_filter(df)
        return results

    # ------------------------------------------------------------------
    # Отбраковка выбросов: расстояние Махаланобиса (χ²-критерий)
    # ------------------------------------------------------------------

    def _reject_outliers_mahalanobis(
        self,
        df: pd.DataFrame,
        cols: list[str],
    ) -> pd.DataFrame:
        """
        Отбраковка выбросов по расстоянию Махаланобиса.

        Вычисляет ковариационную матрицу Σ (3×3), медианный центр μ,
        затем для каждой точки — квадрат расстояния Махаланобиса:
            D² = (x − μ)ᵀ Σ⁻¹ (x − μ)

        D² ~ χ²(3) — порог берётся из квантиля χ²(3, α).
        По умолчанию α = 0.997 (≈ 3σ для одномерного нормального
        распределения), порог ≈ 13.8.

        Точки с D² > порога заменяются на NaN по всем трём осям.
        """
        vals = df[cols].to_numpy()
        valid_mask = ~np.isnan(vals).any(axis=1)
        if valid_mask.sum() < 5:
            logger.warning(
                "Махаланобис: недостаточно точек для оценки ковариации "
                "(< 5). Отбраковка не выполняется."
            )
            return df

        valid_vals = vals[valid_mask]

        # Робастный центр: медиана
        center = np.median(valid_vals, axis=0)

        # Ковариационная матрица (робастная оценка через медиану)
        centered = valid_vals - center
        cov = np.cov(centered, rowvar=False)

        # Регуляризация: добавляем малую диагональ для численной устойчивости
        cov_reg = cov + np.eye(3) * 1e-12

        try:
            cov_inv = np.linalg.pinv(cov_reg, hermitian=True)
        except np.linalg.LinAlgError:
            logger.warning(
                "Махаланобис: ковариационная матрица вырождена. "
                "Отбраковка не выполняется."
            )
            return df

        # Расстояние Махаланобиса для всех точек
        centered_all = vals - center
        mahalanobis_sq = np.sum((centered_all @ cov_inv) * centered_all, axis=1)

        # χ²(3, 0.997) ≈ 13.8
        threshold = self.outlier_chi2_threshold
        outlier_mask = mahalanobis_sq > threshold

        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            df.loc[outlier_mask, cols] = np.nan
            logger.info(
                "Махаланобис: отбраковано %d из %d точек "
                "(порог χ²=%.1f, уровень значимости %.3f).",
                n_outliers, len(df),
                threshold,
                1.0 - chi2.cdf(threshold, df=3),
            )

        return df

    # ------------------------------------------------------------------
    # Отбраковка выбросов: метод трёх сигм
    # ------------------------------------------------------------------

    def _reject_outliers_sigma(
        self,
        df: pd.DataFrame,
        cols: list[str],
    ) -> pd.DataFrame:
        """
        Отбраковка выбросов по правилу трёх сигм.

        Для каждой координатной оси независимо:
            |x_i − μ| > n_sigma · σ  →  NaN

        Используется робастная оценка: μ = медиана, σ = 1.4826 · MAD.
        """
        n_sigma = self.outlier_sigma_n
        for c in cols:
            vals = df[c].to_numpy(dtype=float)
            valid = vals[~np.isnan(vals)]
            if len(valid) < 3:
                continue
            center = np.median(valid)
            mad = np.median(np.abs(valid - center))
            sigma = 1.4826 * mad if mad > 1e-15 else np.std(valid, ddof=1)
            threshold = max(n_sigma * sigma, 1e-12)
            mask = np.abs(vals - center) > threshold
            n_out = mask.sum()
            if n_out > 0:
                df.loc[mask, c] = np.nan
                logger.info("Sigma-отбраковка: %d выбросов по оси %s", n_out, c)
        return df

    # ------------------------------------------------------------------
    # Отбраковка выбросов: метод межквартильного размаха (IQR)
    # ------------------------------------------------------------------

    def _reject_outliers_iqr(
        self,
        df: pd.DataFrame,
        cols: list[str],
    ) -> pd.DataFrame:
        """
        Отбраковка выбросов по межквартильному размаху.

        Для каждой координатной оси независимо:
            x_i < Q1 − k·IQR  или  x_i > Q3 + k·IQR  →  NaN
        """
        k = self.outlier_iqr_k
        for c in cols:
            vals = df[c].to_numpy(dtype=float)
            valid = vals[~np.isnan(vals)]
            if len(valid) < 4:
                continue
            q1 = np.percentile(valid, 25)
            q3 = np.percentile(valid, 75)
            iqr = q3 - q1
            if iqr < 1e-15:
                continue
            lo = q1 - k * iqr
            hi = q3 + k * iqr
            mask = (vals < lo) | (vals > hi)
            n_out = mask.sum()
            if n_out > 0:
                df.loc[mask, c] = np.nan
                logger.info("IQR-отбраковка: %d выбросов по оси %s", n_out, c)
        return df

    # ------------------------------------------------------------------
    # Алгоритмы фильтрации
    # ------------------------------------------------------------------

    def _apply_filter_algorithm(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Применяет выбранный фильтр к координатным колонкам."""
        if self.filter_type == "moving_average":
            return self._filter_moving_average(df, cols)
        elif self.filter_type == "median":
            return self._filter_median(df, cols)
        elif self.filter_type == "savitzky_golay":
            return self._filter_savitzky_golay(df, cols)
        elif self.filter_type == "adaptive":
            return self._filter_adaptive(df, cols)
        return df

    def _filter_moving_average(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Скользящее среднее с окном window_size."""
        result = df.copy()
        for c in cols:
            result[c] = df[c].rolling(
                window=self.window_size, center=True, min_periods=1
            ).mean()
        return result

    def _filter_median(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """Медианный фильтр с окном window_size."""
        result = df.copy()
        for c in cols:
            result[c] = df[c].rolling(
                window=self.window_size, center=True, min_periods=1
            ).median()
        return result

    def _filter_savitzky_golay(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """
        Фильтр Савицкого–Голея (polyorder=3).

        Окно должно быть нечётным и > polyorder.
        """
        window = self.window_size
        if window % 2 == 0:
            window += 1
        if window <= 3:
            window = 5

        # Ограничение: окно не может быть больше числа валидных точек
        valid_count = (~np.isnan(df[cols[0]].to_numpy(dtype=float))).sum()
        window = min(window, valid_count)
        if window % 2 == 0:
            window -= 1
        if window < 5:
            logger.warning(
                "Savitzky-Golay: недостаточно точек (%d) для окна %d. "
                "Возвращается исходный ряд.",
                valid_count, window,
            )
            return df

        result = df.copy()
        for c in cols:
            vals = df[c].to_numpy(dtype=float)
            nan_mask = np.isnan(vals)
            if nan_mask.any():
                # Интерполируем NaN перед фильтрацией
                valid_idx = np.where(~nan_mask)[0]
                if len(valid_idx) < window:
                    result[c] = vals  # Возвращаем без фильтрации
                    continue
                vals_interp = np.interp(
                    np.arange(len(vals)), valid_idx, vals[valid_idx]
                )
            else:
                vals_interp = vals
            result[c] = savgol_filter(
                vals_interp, window_length=window, polyorder=3
            )
        return result

    def _filter_adaptive(
        self, df: pd.DataFrame, cols: list[str]
    ) -> pd.DataFrame:
        """
        Адаптивный фильтр: ширина окна обратно пропорциональна числу спутников.

        W_adapt = W_base * (n_sat_base / n_sat[i]), но не менее 3.

        Реализован через цикл по эпохам (документировано в РПЗ).
        Для больших выборок может применяться векторизация через
        кумулятивные суммы — оставлено как улучшение (P2).
        """
        result = df.copy()
        if "n_sats" in df.columns:
            n_sats = df["n_sats"].to_numpy(dtype=float)
        elif "sat_count" in df.columns:
            n_sats = df["sat_count"].to_numpy(dtype=float)
        else:
            logger.warning("Адаптивный фильтр: нет колонки n_sats, fallback на moving_average")
            return self._filter_moving_average(df, cols)

        n_sats = np.nan_to_num(n_sats, nan=1.0)
        n_sat_base = float(np.median(n_sats[n_sats > 0])) if (n_sats > 0).any() else 8.0

        for c in cols:
            vals = df[c].to_numpy(dtype=float)
            filtered = np.full_like(vals, np.nan)
            n = len(vals)

            for i in range(n):
                if np.isnan(vals[i]):
                    continue
                w_adapt = max(3, int(self.window_size * n_sat_base / max(n_sats[i], 1)))
                half = w_adapt // 2
                lo = max(0, i - half)
                hi = min(n, i + half + 1)
                window_vals = vals[lo:hi]
                window_vals = window_vals[~np.isnan(window_vals)]
                if len(window_vals) > 0:
                    filtered[i] = np.mean(window_vals)

            result[c] = filtered

        return result

    # ------------------------------------------------------------------
    # Helpers (public API)
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_columns(df: pd.DataFrame) -> list[str]:
        """
        Находит координатные колонки в DataFrame.

        Ищет X/X_raw, Y/Y_raw, Z/Z_raw (первые найденные).
        Публичный метод для использования из main.py и других модулей.
        """
        out = []
        for axis in ("X", "Y", "Z"):
            for candidate in (axis, f"{axis}_raw"):
                if candidate in df.columns:
                    out.append(candidate)
                    break
        return out

    # Обратная совместимость
    _resolve_columns = resolve_columns