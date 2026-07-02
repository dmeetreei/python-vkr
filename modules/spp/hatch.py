"""
Hatch-фильтр (carrier-phase smoothing) для кодовых псевдодальностей.

Реализует сглаживание кодовых измерений фазовыми (Hatch filter)
с детектором срывов циклов (CMC — Code-Minus-Carrier).

Вычислительное ядро скомпилировано в машинный код через @njit (numba).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from numba import njit

from modules.constants import CONST

logger = logging.getLogger(__name__)

try:

    @njit(cache=True, fastmath=True)
    def _hatch_filter_numba(
        code_arr: np.ndarray,
        phase_arr: np.ndarray,
        wavelength: float,
        max_window: int,
        cycle_slip_threshold: float,
    ) -> np.ndarray:
        """
        Numba-скомпилированный Hatch-фильтр для одного спутника.

        Parameters
        ----------
        code_arr : (n_epochs,) float64
            Кодовые псевдодальности.
        phase_arr : (n_epochs,) float64
            Фазовые измерения (в циклах).
        wavelength : float
            Длина волны несущей, м.
        max_window : int
            Максимальное окно сглаживания.
        cycle_slip_threshold : float
            Порог обнаружения срывов циклов, м.

        Returns
        -------
        smoothed_arr : (n_epochs,) float64
            Сглаженные кодовые псевдодальности (NaN — нет данных).
        """
        n = len(code_arr)
        smoothed_arr = np.full(n, np.nan)
        smoothed_prev = np.nan
        phase_prev_m = np.nan
        code_prev_raw = np.nan
        win_count = 0

        for k in range(n):
            code = code_arr[k]
            phase_raw = phase_arr[k]

            if np.isnan(code) or np.isnan(phase_raw):
                smoothed_prev = np.nan
                phase_prev_m = np.nan
                code_prev_raw = np.nan
                win_count = 0
                continue

            phase_m = phase_raw * wavelength

            if np.isnan(smoothed_prev) or win_count == 0:
                smoothed_prev = code
                phase_prev_m = phase_m
                code_prev_raw = code
                win_count = 1
                smoothed_arr[k] = code
                continue

            gf_jump = abs((phase_m - phase_prev_m) - (code - code_prev_raw))
            if gf_jump > cycle_slip_threshold:
                smoothed_prev = code
                phase_prev_m = phase_m
                code_prev_raw = code
                win_count = 1
                smoothed_arr[k] = code
                continue

            # Увеличиваем счётчик ДО вычисления веса:
            # вторая валидная эпоха: win_count=1 → win_count=2 → alpha=1/2.
            win_count += 1
            w = min(win_count, max_window)
            alpha = 1.0 / w
            code_smoothed = (
                alpha * code
                + (1.0 - alpha) * (smoothed_prev + phase_m - phase_prev_m)
            )

            smoothed_prev = code_smoothed
            phase_prev_m = phase_m
            code_prev_raw = code
            smoothed_arr[k] = code_smoothed

        return smoothed_arr

    _HAS_NUMBA = True

except ImportError:
    _HAS_NUMBA = False

    def _hatch_filter_numba(
        code_arr: np.ndarray,
        phase_arr: np.ndarray,
        wavelength: float,
        max_window: int,
        cycle_slip_threshold: float,
    ) -> np.ndarray:
        """Fallback-реализация Hatch-фильтра на чистом Python (без numba)."""
        n = len(code_arr)
        smoothed_arr = np.full(n, np.nan)
        smoothed_prev: Optional[float] = None
        phase_prev_m: Optional[float] = None
        code_prev_raw: Optional[float] = None
        win_count = 0

        for k in range(n):
            code = code_arr[k]
            phase_raw = phase_arr[k]

            if np.isnan(code) or np.isnan(phase_raw):
                smoothed_prev = None
                phase_prev_m = None
                code_prev_raw = None
                win_count = 0
                continue

            phase_m = phase_raw * wavelength

            if smoothed_prev is None or win_count == 0:
                smoothed_prev = code
                phase_prev_m = phase_m
                code_prev_raw = code
                win_count = 1
                smoothed_arr[k] = code
                continue

            gf_jump = abs((phase_m - phase_prev_m) - (code - code_prev_raw))
            if gf_jump > cycle_slip_threshold:
                smoothed_prev = code
                phase_prev_m = phase_m
                code_prev_raw = code
                win_count = 1
                smoothed_arr[k] = code
                continue

            win_count += 1
            w = min(win_count, max_window)
            alpha = 1.0 / w
            code_smoothed = (
                alpha * code
                + (1.0 - alpha) * (smoothed_prev + phase_m - phase_prev_m)
            )

            smoothed_prev = code_smoothed
            phase_prev_m = phase_m
            code_prev_raw = code
            smoothed_arr[k] = code_smoothed

        return smoothed_arr


class HatchFilter:
    """
    Сглаживание кодовых псевдодальностей фазовыми измерениями.

    После сглаживания ЗАМЕНЯЕТ исходные колонки {code_type}_<prn>
    сглаженными значениями, чтобы SPP-решатель использовал их напрямую.
    """

    def __init__(
        self,
        code_type: str = "C1",
        phase_type: Optional[str] = None,
        wavelength: Optional[float] = None,
        max_window: int = 100,
        cycle_slip_threshold: float = 10.0,
    ):
        """
        Parameters
        ----------
        code_type : str
            Тип кодового измерения (C1, P1, P2).
        phase_type : str or None
            Тип фазового измерения. Если None — выбирается автоматически:
            C1/P1 → L1, P2/C2 → L2.
        wavelength : float or None
            Длина волны для phase_type, м. Если None — выбирается
            автоматически по code_type.
        max_window : int
            Максимальное окно сглаживания (эпох).
        cycle_slip_threshold : float
            Порог обнаружения срывов циклов по CMC, м.
        """
        self.code_type = code_type

        # Автовыбор фазы и длины волны по типу кода
        if phase_type is None:
            if code_type in ("P2", "C2"):
                self.phase_type = "L2"
                self.wavelength = wavelength if wavelength is not None else CONST.L2_WAVELENGTH
            else:
                self.phase_type = "L1"
                self.wavelength = wavelength if wavelength is not None else CONST.L1_WAVELENGTH
        else:
            self.phase_type = phase_type
            self.wavelength = wavelength if wavelength is not None else CONST.L1_WAVELENGTH
        self.max_window = max_window
        self.cycle_slip_threshold = cycle_slip_threshold

    def apply(self, obs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Применяет Hatch-фильтр к DataFrame измерений.

        Returns
        -------
        pd.DataFrame
            Копия obs_df, в которой колонки {code_type}_<prn> заменены
            сглаженными значениями.
        """
        logger.info(
            "Hatch filter: code=%s, phase=%s, λ=%.4f м, window=%d",
            self.code_type, self.phase_type, self.wavelength, self.max_window,
        )

        df = obs_df.copy()
        code_cols = [c for c in df.columns if c.startswith(f"{self.code_type}_")]

        for col in code_cols:
            prn = col[len(self.code_type) + 1:]
            phase_col = f"{self.phase_type}_{prn}"

            if phase_col not in df.columns:
                continue

            code_arr = df[col].to_numpy(dtype=float)
            phase_arr = df[phase_col].to_numpy(dtype=float)

            smoothed_arr = _hatch_filter_numba(
                code_arr, phase_arr, self.wavelength,
                self.max_window, self.cycle_slip_threshold,
            )

            df[col] = smoothed_arr

        return df