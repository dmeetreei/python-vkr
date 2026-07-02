"""
Калькулятор эфемерид: вычисление координат спутников ГНСС.

Поддерживает:
  - Broadcast ephemeris (Keplerian elements, IS-GPS-200)
  - SP3 precise ephemeris (Lagrange interpolation, IGS standard)

Поправки (IS-GPS-200, раздел 20.3.3.3.3):
  - Полиномиальная поправка часов: dt_sat = af0 + af1*dt + af2*dt^2
  - Релятивистская поправка: dt_rel = -2 * sqrt(GM * a) * e * sin(E) / c^2
  - TGD (групповая задержка) для одночастотных пользователей L1
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from modules.constants import CONST

logger = logging.getLogger(__name__)

# Фиксированный порядок интерполяции Лагранжа (IGS standard)
_LAGRANGE_ORDER = 9

# Максимальное число итераций уравнения Кеплера
_MAX_KEPLER_ITER = 12

# Допуск сходимости уравнения Кеплера
_KEPLER_TOL = 1e-12

# Порог экстраполяции SP3 (секунды): если узел дальше 15 минут — отказ
_SP3_EXTRAPOLATION_LIMIT_S = 900.0


class EphemerisCalculator:
    """
    Вычисляет координаты спутников в ECEF на заданный момент времени.

    Поддерживает broadcast-эфемериды (GPS, Kepler) и SP3-эфемериды
    (интерполяция полиномом Лагранжа 9-го порядка).
    """

    def __init__(self, eph_df: pd.DataFrame):
        """
        Parameters
        ----------
        eph_df : pd.DataFrame
            Эфемериды (из RinexReader.read_nav_file() или read_sp3_file()).
        """
        self._eph_by_prn = self._index_ephemeris(eph_df)
        self._is_sp3 = "X" in eph_df.columns and "Y" in eph_df.columns

    @property
    def is_sp3(self) -> bool:
        return self._is_sp3

    def __contains__(self, prn: str) -> bool:
        return prn in self._eph_by_prn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_position(
        self, t: pd.Timestamp, prn: str
    ) -> Optional[np.ndarray]:
        """
        Вычисляет координаты спутника в ECEF на момент t.

        Returns
        -------
        np.ndarray shape (3,) or None.
        """
        if prn not in self._eph_by_prn:
            return None

        if self._is_sp3:
            return self._sp3_interpolate(t, self._eph_by_prn[prn])
        else:
            eph = self._find_best_ephemeris(t, self._eph_by_prn[prn])
            if eph is None:
                return None
            return self._compute_kepler(t, eph)

    def get_sat_clock_correction(
        self, t: pd.Timestamp, prn: str
    ) -> Optional[float]:
        """
        Вычисляет поправку часов спутника (секунды) на момент t.

        Поправка включает полиномиальную часть (af0, af1, af2),
        релятивистскую поправку и TGD.

        Returns
        -------
        float — поправка часов в секундах, или None.
        """
        if prn not in self._eph_by_prn or self._is_sp3:
            # Для SP3 поправка часов уже в поле clock (SP3 содержит часы напрямую)
            return None

        eph = self._find_best_ephemeris(t, self._eph_by_prn[prn])
        if eph is None:
            return None

        return self._compute_sat_clock(t, eph)

    def get_sp3_clock(
        self, t: pd.Timestamp, prn: str
    ) -> Optional[float]:
        """
        Возвращает поправку часов спутника из SP3 (секунды).

        Интерполирует поле clock полиномом Лагранжа 9-го порядка.
        """
        if not self._is_sp3 or prn not in self._eph_by_prn:
            return None

        sp3_group = self._eph_by_prn[prn]
        if sp3_group.empty or "clock" not in sp3_group.columns:
            return None

        # Используем тот же механизм интерполяции, что и для координат
        times = sp3_group["time"].values
        clock_vals = sp3_group["clock"].values

        t_ord = t.to_datetime64()
        idx = np.searchsorted(times, t_ord)
        if idx == 0:
            idx = 1
        elif idx >= len(times):
            idx = len(times) - 2

        order = _LAGRANGE_ORDER
        half = order // 2
        lo = max(0, idx - half)
        hi = min(len(times), lo + order + 1)
        if hi == len(times):
            lo = max(0, hi - order - 1)
        node_indices = np.arange(lo, hi)

        dt_k = (times[node_indices] - t_ord) / np.timedelta64(1, 's')

        if dt_k[0] > _SP3_EXTRAPOLATION_LIMIT_S or dt_k[-1] < -_SP3_EXTRAPOLATION_LIMIT_S:
            return None

        tol_s = 1e-9
        for k, dk in enumerate(dt_k):
            if abs(dk) < tol_s:
                return float(clock_vals[node_indices[k]])

        weights = EphemerisCalculator._lagrange_weights(dt_k)
        return float(np.dot(weights, clock_vals[node_indices]))

    # ------------------------------------------------------------------
    # Internals — индексация
    # ------------------------------------------------------------------

    @staticmethod
    def _index_ephemeris(eph_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        by_prn = {}
        for prn, group in eph_df.groupby("PRN"):
            sort_col = "time" if "time" in group.columns else "toc"
            by_prn[prn] = group.sort_values(sort_col)
        return by_prn

    # ------------------------------------------------------------------
    # Broadcast ephemeris
    # ------------------------------------------------------------------

    @staticmethod
    def _find_best_ephemeris(
        t: pd.Timestamp, eph_group: pd.DataFrame
    ) -> Optional[pd.Series]:
        if eph_group.empty:
            return None

        toc_series = eph_group["toc"]
        if not isinstance(toc_series.iloc[0], pd.Timestamp):
            return None

        diff_seconds = np.abs(
            (toc_series - t).dt.total_seconds().to_numpy(dtype=float)
        )
        within_window = diff_seconds < 7200

        if not np.any(within_window):
            return None

        diff_seconds[~within_window] = np.inf
        best_idx = int(np.argmin(diff_seconds))
        if np.isinf(diff_seconds[best_idx]):
            return None
        return eph_group.iloc[best_idx]

    @staticmethod
    def _compute_kepler(
        t: pd.Timestamp, eph: pd.Series
    ) -> Optional[np.ndarray]:
        """Вычисляет координаты спутника GPS по кеплеровским элементам."""
        try:
            toc = eph["toc"]
            toe_sec = eph["toe_sec"]
            week = eph.get("week", None)

            if isinstance(toc, pd.Timestamp):
                dt_toc = (t - toc).total_seconds()
            else:
                return None

            # Восстанавливаем время TOE
            toe_time = EphemerisCalculator._recover_toe_time(toc, toe_sec, week)

            if toe_time is None:
                return None

            # Время передачи сигнала: dt от TOE (IS-GPS-200, раздел 20.3.3.3.3.1)
            dt = (t - toe_time).total_seconds()

            sqrt_a = eph["sqrt_A"]
            a = sqrt_a ** 2
            n0 = np.sqrt(CONST.GM / a ** 3)
            n = n0 + eph["delta_n"]
            M0 = eph["M0"]
            M = M0 + n * dt

            e = eph["e"]
            E = M
            converged = False
            for _ in range(_MAX_KEPLER_ITER):
                E_new = M + e * np.sin(E)
                if abs(E_new - E) < _KEPLER_TOL:
                    E = E_new
                    converged = True
                    break
                E = E_new

            if not converged:
                logger.warning(
                    "Kepler: итерации не сошлись для PRN=%s на t=%s (|ΔE|=%.2e)",
                    eph.get("PRN", "?"), t, abs(E_new - E),
                )
                return None

            sin_v = np.sqrt(1 - e ** 2) * np.sin(E) / (1 - e * np.cos(E))
            cos_v = (np.cos(E) - e) / (1 - e * np.cos(E))
            v = np.arctan2(sin_v, cos_v)

            phi = v + eph["omega"]

            delta_u = eph["Cus"] * np.sin(2 * phi) + eph["Cuc"] * np.cos(2 * phi)
            delta_r = eph["Crs"] * np.sin(2 * phi) + eph["Crc"] * np.cos(2 * phi)
            delta_i = eph["Cis"] * np.sin(2 * phi) + eph["Cic"] * np.cos(2 * phi)

            u = phi + delta_u
            r = a * (1 - e * np.cos(E)) + delta_r
            i = eph["i0"] + delta_i + eph["iDOT"] * dt

            x_orb = r * np.cos(u)
            y_orb = r * np.sin(u)

            # Поправка долготы восходящего узла относительно TOE
            OMEGA = (
                eph["OMEGA0"]
                + (eph["OMEGADOT"] - CONST.WGS84_OMEGADOT_E) * dt
                - CONST.WGS84_OMEGADOT_E * toe_sec
            )

            X = x_orb * np.cos(OMEGA) - y_orb * np.cos(i) * np.sin(OMEGA)
            Y = x_orb * np.sin(OMEGA) + y_orb * np.cos(i) * np.cos(OMEGA)
            Z = y_orb * np.sin(i)

            return np.array([X, Y, Z])

        except (ValueError, IndexError, KeyError, AttributeError) as e:
            logger.warning(
                "Kepler: ошибка (t=%s, PRN=%s): %s",
                t, eph.get("PRN", "?"), e,
            )
            return None

    @staticmethod
    def _compute_sat_clock(
        t: pd.Timestamp, eph: pd.Series
    ) -> Optional[float]:
        """
        Вычисляет поправку часов спутника (секунды).

        dt_sat = af0 + af1*(t - toc) + af2*(t - toc)^2 + dt_rel - TGD

        IS-GPS-200, раздел 20.3.3.3.3.1.
        """
        try:
            toc = eph["toc"]
            if isinstance(toc, pd.Timestamp):
                dt_toc = (t - toc).total_seconds()
            else:
                return None

            af0 = eph["af0"]
            af1 = eph.get("af1", 0.0)
            af2 = eph.get("af2", 0.0)

            # Полиномиальная часть
            dt_sat = af0 + af1 * dt_toc + af2 * dt_toc ** 2

            # Релятивистская поправка (IS-GPS-200, раздел 20.3.3.3.3.1)
            sqrt_a = eph["sqrt_A"]
            a = sqrt_a ** 2
            e = eph["e"]
            M0 = eph["M0"]
            n0 = np.sqrt(CONST.GM / a ** 3)
            n = n0 + eph.get("delta_n", 0.0)
            M = M0 + n * dt_toc

            # Решаем уравнение Кеплера упрощённо для релятивистской поправки
            E = M
            for _ in range(_MAX_KEPLER_ITER):
                E_new = M + e * np.sin(E)
                if abs(E_new - E) < _KEPLER_TOL:
                    E = E_new
                    break
                E = E_new

            dt_rel = -2.0 * np.sqrt(CONST.GM * a) * e * np.sin(E) / (CONST.C ** 2)

            dt_sat += dt_rel

            # TGD (групповая задержка) — вычитается для одночастотного L1
            tgd = eph.get("TGD", 0.0)
            if not isinstance(tgd, (int, float)) or np.isnan(tgd):
                tgd = 0.0
            dt_sat -= tgd

            return float(dt_sat)

        except (ValueError, IndexError, KeyError, AttributeError) as e:
            logger.warning(
                "Clock: ошибка (t=%s, PRN=%s): %s",
                t, eph.get("PRN", "?"), e,
            )
            return None

    @staticmethod
    def _recover_toe_time(
        toc: pd.Timestamp, toe_sec: float, week: Optional[float]
    ) -> Optional[pd.Timestamp]:
        """
        Восстанавливает абсолютное время TOE из toe_sec (секунды недели GPS)
        и номера недели.

        Если week отсутствует, оценивает неделю по toc.
        """
        try:
            if week is not None and not np.isnan(week):
                week_int = int(week)
            else:
                # Оценка недели по toc (GPS epoch: 1980-01-06)
                gps_epoch = pd.Timestamp("1980-01-06")
                week_int = int((toc - gps_epoch).total_seconds() / 604800.0)

            # Корректировка rollover: toe_sec может быть чуть больше 604800
            # (спутник пролетел границу недели)
            toe_sec_clamped = toe_sec % 604800.0

            gps_epoch = pd.Timestamp("1980-01-06")
            toe_time = gps_epoch + pd.Timedelta(weeks=week_int) + pd.Timedelta(seconds=toe_sec_clamped)

            return toe_time

        except (ValueError, OverflowError) as e:
            logger.warning("Не удалось восстановить TOE: toe_sec=%s, week=%s: %s", toe_sec, week, e)
            return None

    # ------------------------------------------------------------------
    # SP3 precise ephemeris
    # ------------------------------------------------------------------

    @staticmethod
    def _sp3_interpolate(
        t: pd.Timestamp, sp3_group: pd.DataFrame
    ) -> Optional[np.ndarray]:
        """Интерполяция полиномом Лагранжа 9-го порядка (IGS standard)."""
        if sp3_group.empty:
            return None

        times = sp3_group["time"].values
        x_vals = sp3_group["X"].values
        y_vals = sp3_group["Y"].values
        z_vals = sp3_group["Z"].values

        t_ord = t.to_datetime64()
        idx = np.searchsorted(times, t_ord)
        if idx == 0:
            idx = 1
        elif idx >= len(times):
            idx = len(times) - 2

        order = _LAGRANGE_ORDER
        half = order // 2
        lo = max(0, idx - half)
        hi = min(len(times), lo + order + 1)
        if hi == len(times):
            lo = max(0, hi - order - 1)
        node_indices = np.arange(lo, hi)

        dt_k = (times[node_indices] - t_ord) / np.timedelta64(1, 's')

        if dt_k[0] > _SP3_EXTRAPOLATION_LIMIT_S or dt_k[-1] < -_SP3_EXTRAPOLATION_LIMIT_S:
            logger.warning("SP3: t=%s — экстраполяция запрещена (>15 мин)", t)
            return None

        tol_s = 1e-9
        for k, dk in enumerate(dt_k):
            if abs(dk) < tol_s:
                j = node_indices[k]
                return np.array([x_vals[j], y_vals[j], z_vals[j]])

        # Вычисляем барицентрические веса Лагранжа однократно,
        # затем интерполируем все три компоненты
        weights = EphemerisCalculator._lagrange_weights(dt_k)

        x_interp = float(np.dot(weights, x_vals[node_indices]))
        y_interp = float(np.dot(weights, y_vals[node_indices]))
        z_interp = float(np.dot(weights, z_vals[node_indices]))

        return np.array([x_interp, y_interp, z_interp])

    @staticmethod
    def _lagrange_weights(x_nodes: np.ndarray) -> np.ndarray:
        """
        Вычисляет барицентрические веса Лагранжа для заданных узлов.

        Веса не зависят от интерполируемых значений — могут быть
        использованы для интерполяции X, Y, Z без пересчёта.

        Parameters
        ----------
        x_nodes : (n,) ndarray
            Абсциссы узлов (смещённые так, что 0 — точка интерполяции).

        Returns
        -------
        weights : (n,) ndarray
            Веса Лагранжа: L_i(0) = prod_{j≠i} (-x_j) / prod_{j≠i} (x_i - x_j).
        """
        n = len(x_nodes)
        weights = np.ones(n)

        for i in range(n):
            for j in range(n):
                if i != j:
                    weights[i] *= -x_nodes[j] / (x_nodes[i] - x_nodes[j])

        return weights