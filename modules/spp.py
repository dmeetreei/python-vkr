"""
Модуль Single Point Positioning (SPP) — решение навигационной задачи
по кодовым псевдодальностям методом наименьших квадратов.

Реализует:
  - Вычисление координат и поправки часов приёмника
  - Вычисление DOP (GDOP, PDOP, HDOP, VDOP, TDOP)
  - Вычисление азимута и угла возвышения спутников
  - Сглаживание псевдодальностей фазовыми измерениями (Hatch filter)
  - Обнаружение срывов циклов (cycle slip detection)
  - Ионосферно-свободную комбинацию (L1/L2)

Основан на IS-GPS-200 и RTCA DO-229D.

Численная реализация:
  - Решение взвешенного МНК через QR-разложение (scipy.linalg.qr)
    вместо прямого обращения матрицы нормальных уравнений,
    что исключает возведение числа обусловленности в квадрат.
  - Матрица весовых коэффициентов извлекается из R-матрицы QR-разложения
    как (R^T R)^{-1} через solve_triangular (без np.linalg.inv).
  - Hatch-фильтр скомпилирован в машинный код через @njit (numba).
  - Сборка матриц H, y, w полностью векторизована (без циклов for
    на уровне интерпретатора Python).
"""

import logging
from typing import Optional
from numba import njit
import numpy as np
import pandas as pd
from scipy.linalg import qr, solve_triangular

from modules.constants import CONST

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Hatch-фильтр: вынесен в отдельную numba-jit-функцию
# ------------------------------------------------------------------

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

            # Проверка срывов циклов: CMC (Code-Minus-Carrier)
            # Используется предыдущий сырой код (code_prev_raw), а не
            # сглаженный (smoothed_prev), чтобы исключить маскировку
            # фазовых скачков инерционностью Hatch-фильтра.
            gf_jump = abs((phase_m - phase_prev_m) - (code - code_prev_raw))
            if gf_jump > cycle_slip_threshold:
                smoothed_prev = code
                phase_prev_m = phase_m
                code_prev_raw = code
                win_count = 1
                smoothed_arr[k] = code
                continue

            # Hatch filter
            w = min(win_count, max_window)
            alpha = 1.0 / w
            code_smoothed = (
                alpha * code
                + (1.0 - alpha) * (smoothed_prev + phase_m - phase_prev_m)
            )

            smoothed_prev = code_smoothed
            phase_prev_m = phase_m
            code_prev_raw = code
            win_count = w + 1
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

            w = min(win_count, max_window)
            alpha = 1.0 / w
            code_smoothed = (
                alpha * code
                + (1.0 - alpha) * (smoothed_prev + phase_m - phase_prev_m)
            )

            smoothed_prev = code_smoothed
            phase_prev_m = phase_m
            code_prev_raw = code
            win_count = w + 1
            smoothed_arr[k] = code_smoothed

        return smoothed_arr


# ------------------------------------------------------------------
# SppSolver
# ------------------------------------------------------------------


class SppSolver:
    """
    Решатель SPP по кодовым псевдодальностям.

    Принимает DataFrame измерений (из RinexReader) и DataFrame эфемерид
    (из RinexReader.read_nav_file()), решает навигационную задачу для
    каждой эпохи методом взвешенного наименьших квадратов через QR-разложение.
    """

    def __init__(
        self,
        max_iter: int = 10,
        tol: float = 1e-4,
        elev_mask: float = 10.0,
        use_weighted: bool = True,
    ):
        """
        Parameters
        ----------
        max_iter : int
            Максимальное число итераций МНК.
        tol : float
            Допуск сходимости по норме поправки, м.
        elev_mask : float
            Маска по углу возвышения, градусы. Спутники ниже маски исключаются.
        use_weighted : bool
            Использовать взвешенный МНК (вес ~ sin²(elev)).
        """
        self.max_iter = max_iter
        self.tol = tol
        self.elev_mask = elev_mask
        self.use_weighted = use_weighted
        self._elev_mask_rad = np.radians(elev_mask)

    # ------------------------------------------------------------------
    # Public: solve
    # ------------------------------------------------------------------

    def solve(
        self,
        obs_df: pd.DataFrame,
        eph_df: pd.DataFrame,
        obs_type: str = "C1",
        iono_free: bool = False,
        hatch_smooth: bool = False,
        sp3_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Основной метод: решает SPP для каждой эпохи.

        Parameters
        ----------
        obs_df : pd.DataFrame
            Измерения из RinexReader (колонки C1_G01, P2_G01, L1_G01, L2_G01, ...).
        eph_df : pd.DataFrame
            Эфемериды из RinexReader.read_nav_file().
        obs_type : str
            Тип кодового измерения по умолчанию: 'C1', 'P1', 'P2'.
        iono_free : bool
            Использовать ионосферно-свободную комбинацию P1/P2.
        hatch_smooth : bool
            Применить Hatch-фильтр (сглаживание кода фазой).

        Returns
        -------
        pd.DataFrame
            Колонки: time, X, Y, Z, dt, gdop, pdop, hdop, vdop, n_sats,
                     sigma0_sq, + azimuth_<prn>, elevation_<prn> на каждую эпоху.
        """
        logger.info(
            "SPP: obs_type=%s, iono_free=%s, hatch_smooth=%s, elev_mask=%.0f°",
            obs_type, iono_free, hatch_smooth, self.elev_mask,
        )

        if eph_df.empty:
            logger.error("Нет эфемерид — SPP невозможен")
            return pd.DataFrame()

        # Сглаживание кодовых псевдодальностей фазовыми измерениями
        if hatch_smooth:
            obs_df = self.hatch_filter(obs_df, code_type=obs_type)

        # Индексируем эфемериды по PRN для быстрого доступа
        eph_by_prn = self._index_ephemeris(eph_df)

        # Определяем тип эфемерид: broadcast (kepler) или SP3 (XYZ)
        is_sp3 = "X" in eph_df.columns and "Y" in eph_df.columns

        # Векторизованная обработка: группируем по time и применяем солвер
        obs_by_time = obs_df.groupby("time", sort=False)

        results = []
        for t, group in obs_by_time:
            row = group.iloc[0]

            # Собираем измерения
            measurements = self._collect_measurements(row, obs_type, iono_free)
            if len(measurements) < 4:
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            # Начальное приближение — approx position из заголовка RINEX
            approx = self._get_approx(row)

            # Для каждого спутника получаем координаты на момент измерения
            sat_info = []
            for m in measurements:
                prn = m["prn"]
                if prn not in eph_by_prn:
                    continue

                if is_sp3:
                    sat_pos = self._sp3_satellite_position(t, eph_by_prn[prn])
                    if sat_pos is None:
                        continue
                else:
                    eph = self._find_best_ephemeris(t, eph_by_prn[prn])
                    if eph is None:
                        continue
                    sat_pos = self._satellite_position(t, eph)
                    if sat_pos is None:
                        continue

                # Вычисление угла возвышения
                if approx == (0.0, 0.0, 0.0):
                    logger.warning(
                        "APPROX POSITION XYZ не задан — "
                        "маска по углу возвышения отключена (спутник %s)", prn,
                    )
                    azimuth, elevation = 0.0, 90.0
                else:
                    azimuth, elevation = self._azimuth_elevation(
                        sat_pos, approx
                    )
                    if elevation < self.elev_mask:
                        continue

                sat_info.append({
                    "prn": prn,
                    "sat_pos": sat_pos,
                    "pseudorange": m["pseudorange"],
                    "elevation": elevation,
                    "azimuth": azimuth,
                })

            if len(sat_info) < 4:
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            # Решаем МНК
            xyz, dt, dop, sigma0_sq = self._solve_wls(approx, sat_info)

            rec = {
                "time": t,
                "X": xyz[0] if xyz is not None else np.nan,
                "Y": xyz[1] if xyz is not None else np.nan,
                "Z": xyz[2] if xyz is not None else np.nan,
                "dt": dt if dt is not None else np.nan,
                "n_sats": len(sat_info),
                "sigma0_sq": sigma0_sq if sigma0_sq is not None else np.nan,
            }

            if dop:
                rec.update(dop)

            for si in sat_info:
                rec[f"azimuth_{si['prn']}"] = si["azimuth"]
                rec[f"elevation_{si['prn']}"] = si["elevation"]

            results.append(rec)

        df = pd.DataFrame(results)
        logger.info("SPP решён: %d эпох, %d успешных", len(results), df["X"].notna().sum())
        return df

    # ------------------------------------------------------------------
    # Hatch filter
    # ------------------------------------------------------------------

    @staticmethod
    def hatch_filter(
        obs_df: pd.DataFrame,
        code_type: str = "C1",
        phase_type: str = "L1",
        wavelength: Optional[float] = None,
        max_window: int = 100,
        cycle_slip_threshold: float = 10.0,
    ) -> pd.DataFrame:
        """
        Сглаживание кодовых псевдодальностей фазовыми измерениями
        (Hatch filter / carrier-phase smoothing).

        После сглаживания ЗАМЕНЯЕТ исходные колонки {code_type}_<prn>
        сглаженными значениями, чтобы SPP-решатель использовал их напрямую.

        Parameters
        ----------
        obs_df : pd.DataFrame
            Измерения с колонками {code_type}_<prn>, {phase_type}_<prn>.
        code_type : str
            Тип кодового измерения (C1, P1, P2).
        phase_type : str
            Тип фазового измерения (L1, L2).
        wavelength : float or None
            Длина волны для phase_type, м. Если None — используется L1 из CONST.
        max_window : int
            Максимальное окно сглаживания (эпох). После max_window сброс.
        cycle_slip_threshold : float
            Порог обнаружения срывов циклов по CMC (Code-Minus-Carrier), м.

        Returns
        -------
        pd.DataFrame
            Копия obs_df, в которой колонки {code_type}_<prn> заменены
            сглаженными значениями.
        """
        if wavelength is None:
            wavelength = CONST.L1_WAVELENGTH

        logger.info(
            "Hatch filter: code=%s, phase=%s, λ=%.4f м, window=%d",
            code_type, phase_type, wavelength, max_window,
        )

        df = obs_df.copy()

        # Находим все PRN-ы, для которых есть оба типа измерений
        code_cols = [c for c in df.columns if c.startswith(f"{code_type}_")]

        for col in code_cols:
            prn = col[len(code_type) + 1:]
            phase_col = f"{phase_type}_{prn}"

            if phase_col not in df.columns:
                continue

            code_arr = df[col].to_numpy(dtype=float)
            phase_arr = df[phase_col].to_numpy(dtype=float)

            smoothed_arr = _hatch_filter_numba(
                code_arr, phase_arr, wavelength,
                max_window, cycle_slip_threshold,
            )

            # Заменяем исходную колонку сглаженными значениями,
            # чтобы _collect_measurements находила их по тому же имени
            df[col] = smoothed_arr

        return df

    # ------------------------------------------------------------------
    # Internals — measurement collection
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_measurements(
        row: pd.Series, obs_type: str, iono_free: bool
    ) -> list[dict]:
        """Собирает измерения псевдодальностей из строки DataFrame."""
        measurements = []

        code_cols = [c for c in row.index if c.startswith(f"{obs_type}_")]

        for col in code_cols:
            val = row[col]
            if pd.isna(val):
                continue
            prn = col[len(obs_type) + 1:]

            meas = {
                "prn": prn,
                "pseudorange": float(val),
            }

            # Ионосферно-свободная комбинация
            if iono_free:
                p2_col = f"P2_{prn}"
                if obs_type == "P1" and p2_col in row.index and not pd.isna(row[p2_col]):
                    p1 = val
                    p2 = row[p2_col]
                    f1, f2 = CONST.F1, CONST.F2
                    meas["pseudorange"] = float(
                        (f1 ** 2 * p1 - f2 ** 2 * p2) / (f1 ** 2 - f2 ** 2)
                    )
                elif obs_type != "P1":
                    logger.warning(
                        "Iono-free требует obs_type=P1 (получено %s). "
                        "Флаг iono_free проигнорирован для спутника %s — "
                        "используется обычный SPP по L1.",
                        obs_type, prn,
                    )

            approx_x = row.get("approx_x", np.nan)
            approx_y = row.get("approx_y", np.nan)
            approx_z = row.get("approx_z", np.nan)
            if not pd.isna(approx_x):
                meas["approx_xyz"] = (float(approx_x), float(approx_y), float(approx_z))
            else:
                meas["approx_xyz"] = None

            measurements.append(meas)

        return measurements

    # ------------------------------------------------------------------
    # Internals — ephemeris
    # ------------------------------------------------------------------

    @staticmethod
    def _index_ephemeris(eph_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Группирует эфемериды по PRN. Сортирует по time или toc."""
        by_prn = {}
        for prn, group in eph_df.groupby("PRN"):
            sort_col = "time" if "time" in group.columns else "toc"
            by_prn[prn] = group.sort_values(sort_col)
        return by_prn

    @staticmethod
    def _find_best_ephemeris(
        t: pd.Timestamp, eph_group: pd.DataFrame
    ) -> Optional[pd.Series]:
        """
        Находит ближайшую эфемериду по времени (в пределах ±2 часов от TOE).

        Векторизованная реализация: использует numpy для поиска минимума разности
        без Python-цикла по строкам.
        """
        if eph_group.empty:
            return None

        toc_series = eph_group["toc"]
        if not isinstance(toc_series.iloc[0], pd.Timestamp):
            return None

        diff_seconds = np.abs((toc_series - t).dt.total_seconds().to_numpy(dtype=float))
        within_window = diff_seconds < 7200

        if not np.any(within_window):
            return None

        diff_seconds[~within_window] = np.inf
        best_idx = int(np.argmin(diff_seconds))

        if np.isinf(diff_seconds[best_idx]):
            return None

        return eph_group.iloc[best_idx]

    # ------------------------------------------------------------------
    # Internals — satellite position
    # ------------------------------------------------------------------

    @staticmethod
    def _satellite_position(
        t: pd.Timestamp, eph: pd.Series
    ) -> Optional[np.ndarray]:
        """
        Вычисляет координаты спутника GPS в ECEF на момент t
        по broadcast ephemeris (IS-GPS-200).

        Returns
        -------
        np.ndarray shape (3,) — X, Y, Z в ECEF, м.
        """
        try:
            toc = eph["toc"]
            if isinstance(toc, pd.Timestamp):
                dt = (t - toc).total_seconds()
            else:
                return None

            sqrt_a = eph["sqrt_A"]
            a = sqrt_a ** 2
            n0 = np.sqrt(CONST.GM / a ** 3)
            n = n0 + eph["delta_n"]
            M0 = eph["M0"]
            M = M0 + n * dt

            # Решаем уравнение Кеплера
            e = eph["e"]
            E = M
            for _ in range(10):
                E_new = M + e * np.sin(E)
                if abs(E_new - E) < 1e-12:
                    break
                E = E_new

            # Истинная аномалия
            sin_v = np.sqrt(1 - e ** 2) * np.sin(E) / (1 - e * np.cos(E))
            cos_v = (np.cos(E) - e) / (1 - e * np.cos(E))
            v = np.arctan2(sin_v, cos_v)

            # Аргумент широты
            phi = v + eph["omega"]

            # Коррекции
            delta_u = eph["Cus"] * np.sin(2 * phi) + eph["Cuc"] * np.cos(2 * phi)
            delta_r = eph["Crs"] * np.sin(2 * phi) + eph["Crc"] * np.cos(2 * phi)
            delta_i = eph["Cis"] * np.sin(2 * phi) + eph["Cic"] * np.cos(2 * phi)

            u = phi + delta_u
            r = a * (1 - e * np.cos(E)) + delta_r
            i = eph["i0"] + delta_i + eph["iDOT"] * dt

            # Положение в орбитальной плоскости
            x_orb = r * np.cos(u)
            y_orb = r * np.sin(u)

            # Долгота восходящего узла
            OMEGA = (
                eph["OMEGA0"]
                + (eph["OMEGADOT"] - CONST.WGS84_OMEGADOT_E) * dt
                - CONST.WGS84_OMEGADOT_E * eph["toe_sec"]
            )

            # ECEF координаты
            X = x_orb * np.cos(OMEGA) - y_orb * np.cos(i) * np.sin(OMEGA)
            Y = x_orb * np.sin(OMEGA) + y_orb * np.cos(i) * np.cos(OMEGA)
            Z = y_orb * np.sin(i)

            return np.array([X, Y, Z])

        except (ValueError, IndexError, KeyError, AttributeError) as e:
            logger.warning(
                "Ошибка вычисления позиции спутника (t=%s, PRN=%s): %s",
                t, eph.get("PRN", "?"), e,
            )
            return None

    # ------------------------------------------------------------------
    # Internals — azimuth / elevation
    # ------------------------------------------------------------------

    @staticmethod
    def _azimuth_elevation(
        sat_pos: np.ndarray,
        rec_pos: Optional[tuple[float, float, float]] = None,
    ) -> tuple[float, float]:
        """
        Вычисляет азимут и угол возвышения спутника относительно приёмника.

        Returns
        -------
        (azimuth, elevation) в градусах.
        """
        if rec_pos is None:
            rec_pos = (0.0, 0.0, 0.0)

        rx, ry, rz = rec_pos
        dx = sat_pos[0] - rx
        dy = sat_pos[1] - ry
        dz = sat_pos[2] - rz

        lat, lon, _ = SppSolver._ecef_to_geodetic(rx, ry, rz)

        sin_lat = np.sin(lat)
        cos_lat = np.cos(lat)
        sin_lon = np.sin(lon)
        cos_lon = np.cos(lon)

        e = -sin_lon * dx + cos_lon * dy
        n = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
        u = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

        horizontal = np.sqrt(e ** 2 + n ** 2)
        if horizontal < 1e-12:
            elevation = 90.0 if u > 0 else -90.0
        else:
            elevation = np.degrees(np.arctan2(u, horizontal))

        azimuth = np.degrees(np.arctan2(e, n))
        if azimuth < 0:
            azimuth += 360.0

        return float(azimuth), float(elevation)

    @staticmethod
    def _ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
        """ECEF XYZ -> геодезические (lat, lon, h), WGS84."""
        lon = np.arctan2(y, x)
        e2 = CONST.WGS84_E2

        p = np.sqrt(x ** 2 + y ** 2)

        # Guard: сингулярность на полюсах (p → 0, cos(lat) → 0)
        if p < 1e-12:
            lat = np.pi / 2 if z > 0 else -np.pi / 2
            h = abs(z) - CONST.WGS84_A * np.sqrt(1 - e2)
            return float(lat), float(lon), float(h)

        lat = np.arctan2(z, p * (1 - e2))
        for _ in range(10):
            N = CONST.WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
            h = p / np.cos(lat) - N
            lat_new = np.arctan2(z, p * (1 - e2 * N / (N + h)))
            if abs(lat_new - lat) < 1e-12:
                break
            lat = lat_new

        return float(lat), float(lon), float(h)

    # ------------------------------------------------------------------
    # Internals — Earth rotation correction
    # ------------------------------------------------------------------

    @staticmethod
    def _earth_rotation_correction(
        sat_pos: np.ndarray,
        rec_pos: Optional[tuple[float, float, float]] = None,
    ) -> np.ndarray:
        """Коррекция Sagnac-эффекта (вращение Земли за время распространения сигнала)."""
        if rec_pos is None:
            rec_pos = (0.0, 0.0, 0.0)
        rx, ry, rz = rec_pos

        dist = np.sqrt(
            (sat_pos[0] - rx) ** 2 + (sat_pos[1] - ry) ** 2 + (sat_pos[2] - rz) ** 2
        )
        travel_time = dist / CONST.C

        angle = CONST.WGS84_OMEGADOT_E * travel_time
        rot = np.array([
            [np.cos(angle), np.sin(angle), 0],
            [-np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ])
        return rot @ sat_pos

    # ------------------------------------------------------------------
    # Internals — векторная коррекция Сагнака (для массива спутников)
    # ------------------------------------------------------------------

    @staticmethod
    def _earth_rotation_correction_vector(
        sat_positions: np.ndarray,
        rec_pos: np.ndarray,
    ) -> np.ndarray:
        """
        Векторизованная поправка Сагнака для массива спутников.

        Parameters
        ----------
        sat_positions : (n, 3) ndarray
            Координаты спутников в ECEF.
        rec_pos : (3,) ndarray
            Координаты приёмника в ECEF.

        Returns
        -------
        (n, 3) ndarray — скорректированные координаты спутников.
        """
        diffs = sat_positions - rec_pos  # (n, 3)
        dists = np.linalg.norm(diffs, axis=1)  # (n,)
        travel_times = dists / CONST.C

        angles = CONST.WGS84_OMEGADOT_E * travel_times
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        x = sat_positions[:, 0]
        y = sat_positions[:, 1]
        z = sat_positions[:, 2]

        x_rot = cos_a * x + sin_a * y
        y_rot = -sin_a * x + cos_a * y
        z_rot = z

        return np.column_stack([x_rot, y_rot, z_rot])

    # ------------------------------------------------------------------
    # Internals — WLS solver (QR-разложение)
    # ------------------------------------------------------------------

    def _solve_wls(
        self,
        approx: tuple[float, float, float],
        sat_info: list[dict],
    ) -> tuple[Optional[np.ndarray], Optional[float], Optional[dict], Optional[float]]:
        """
        Weighted Least Squares для одной эпохи.

        Решение через QR-разложение (scipy.linalg.qr) с последующей
        проверкой ранга (rank ≥ 4). Условные числа и сингулярные числа
        логируются при rank < 4 для диагностики плохой геометрии.

        Матрица весовых коэффициентов Q вычисляется из R-матрицы
        как (R^T R)^{-1} через solve_triangular — без явного обращения.

        Апостериорная дисперсия единицы веса σ̂₀² вычисляется
        через вектор невязок: σ̂₀² = vᵀWv / (n − 4).

        Returns
        -------
        (xyz, dt, dop_dict, sigma0_sq)
        xyz : np.ndarray shape (3,) — ECEF, м
        dt : float — поправка часов, м (в метрах, умножить на c для секунд)
        dop_dict : dict с gdop, pdop, hdop, vdop, tdop
        sigma0_sq : float — апостериорная дисперсия единицы веса
        """
        if len(sat_info) < 4:
            return None, None, None, None

        xyz = np.array(approx, dtype=float)

        # Защита стартовой точки: если норма < 1e6 м (центр Земли ~ ядро),
        # принудительно устанавливаем точку на поверхности (экватор)
        if np.linalg.norm(xyz) < 1e6:
            xyz = np.array([0.0, 0.0, 6378137.0], dtype=float)
        dt = 0.0

        # Предварительное формирование массивов (вне итерационного цикла)
        n_full = len(sat_info)
        sat_positions = np.array([si["sat_pos"] for si in sat_info])  # (n, 3)
        pseudoranges = np.array([si["pseudorange"] for si in sat_info])  # (n,)
        elev_deg = np.array([si.get("elevation", 45.0) for si in sat_info])  # (n,)

        for iteration in range(self.max_iter):
            # Векторизованная поправка Сагнака
            sat_rot = self._earth_rotation_correction_vector(sat_positions, xyz)  # (n, 3)
            diffs = sat_rot - xyz  # (n, 3)
            dists = np.linalg.norm(diffs, axis=1)  # (n,)

            # Единичные векторы направлений (LOS): ∂R/∂x₀ = (x₀ − x_sat) / R
            #                                      = -(x_sat − x₀) / R
            los = -diffs / dists[:, None]  # (n, 3) — ЗНАК ИСПРАВЛЕН

            H_full = np.column_stack([los, np.ones(n_full)])  # (n, 4)
            y_full = pseudoranges - dists - dt  # (n,)

            # Веса: sin²(elev), с нижней границей = elev_mask (защита от нулевого веса)
            elev_rad = np.radians(elev_deg)
            clipped_elev = np.maximum(elev_rad, self._elev_mask_rad)
            w_full = np.sin(clipped_elev) ** 2 if self.use_weighted else np.ones(n_full)

            # Маска по углу возвышения (использует self.elev_mask)
            keep = elev_rad >= self._elev_mask_rad
            if keep.sum() < 4:
                logger.warning(
                    "_solve_wls: после маски elev_mask=%.1f° осталось %d < 4 спутников",
                    self.elev_mask, keep.sum(),
                )
                return None, None, None, None

            H = H_full[keep, :]  # (m, 4)
            y_vec = y_full[keep]  # (m,)
            w = w_full[keep]  # (m,)

            # Взвешивание строк через broadcasting (O(m²), без плотной диагонали)
            sqrt_w = np.sqrt(w)  # (m,)
            A = sqrt_w[:, None] * H  # (m, 4)
            b = sqrt_w * y_vec  # (m,)

            # QR-разложение: A = Q @ R, решение через solve_triangular
            # cond=None — подавляет предупреждения о сингулярности (rank проверяется ниже)
            Q, R, perm = qr(A, pivoting=True, mode='economic')

            # Ранг через сингулярные числа R (диагональ R после pivoting)
            diag_R = np.abs(np.diag(R))
            rank = int(np.sum(diag_R > 1e-12 * diag_R[0] if diag_R[0] > 0 else diag_R > 1e-12))

            if rank < 4:
                logger.warning(
                    "_solve_wls: rank=%d < 4 (итерация %d, спутников %d). "
                    "Сингулярные числа R: %s. Геометрия вырождена — решение невозможно.",
                    rank, iteration + 1, keep.sum(),
                    np.array2string(diag_R, precision=2, suppress_small=True),
                )
                return None, None, None, None

            # Решение: R @ delta = Qᵀ @ b (с учётом перестановки столбцов)
            Qt_b = Q.T @ b  # (4,)
            delta_perm = solve_triangular(R[:4, :4], Qt_b[:4])  # (4,)
            # Обратная перестановка
            delta = np.zeros(4)
            delta[perm] = delta_perm

            xyz = xyz + delta[:3]
            dt = dt + delta[3]

            if np.linalg.norm(delta[:3]) < self.tol:
                break

        # --- DOP через R-матрицу QR-разложения финальной итерации ---

        # Формируем финальную H и W (после сходимости)
        sat_rot_final = self._earth_rotation_correction_vector(sat_positions, xyz)
        diffs_final = sat_rot_final - xyz
        dists_final = np.linalg.norm(diffs_final, axis=1)
        los_final = -diffs_final / dists_final[:, None]

        H_dop = np.column_stack([los_final, np.ones(n_full)])
        w_dop = np.sin(np.maximum(elev_rad, self._elev_mask_rad)) ** 2 if self.use_weighted else np.ones(n_full)

        keep_dop = elev_rad >= self._elev_mask_rad
        H_dop_masked = H_dop[keep_dop, :]
        w_dop_masked = w_dop[keep_dop]

        if H_dop_masked.shape[0] < 4:
            return xyz, dt, None, None

        sqrt_w_dop = np.sqrt(w_dop_masked)
        A_dop = sqrt_w_dop[:, None] * H_dop_masked

        # Q = (HᵀWH)⁻¹ через R-матрицу QR
        Q_dop, R_dop, _ = qr(A_dop, mode='economic')
        try:
            # R⁻¹
            R_inv = solve_triangular(R_dop[:4, :4], np.eye(4))
            # Q_mat = R⁻¹ (R⁻¹)ᵀ
            Q_mat = R_inv @ R_inv.T
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning("DOP: QR-обращение не удалось (LinAlgError): %s", e)
            return xyz, dt, None, None

        # Апостериорная дисперсия единицы веса
        y_final = pseudoranges[keep_dop] - dists_final[keep_dop] - dt
        v = y_final - H_dop_masked @ np.array([xyz[0], xyz[1], xyz[2], dt])
        n_obs = len(y_final)
        sigma0_sq = float((v.T @ np.diag(w_dop_masked) @ v) / (n_obs - 4)) if n_obs > 4 else np.nan

        # DOP-факторы
        gdop = float(np.sqrt(np.trace(Q_mat)))
        pdop = float(np.sqrt(Q_mat[0, 0] + Q_mat[1, 1] + Q_mat[2, 2]))
        tdop = float(np.sqrt(Q_mat[3, 3]))

        # Поворот координатной подматрицы Q из ECEF в ENU
        lat, lon, _ = self._ecef_to_geodetic(xyz[0], xyz[1], xyz[2])
        sin_lat, cos_lat = np.sin(lat), np.cos(lat)
        sin_lon, cos_lon = np.sin(lon), np.cos(lon)
        R_enu = np.array([
            [-sin_lon,           cos_lon,          0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon,  cos_lat * sin_lon, sin_lat],
        ])
        Q_xyz = Q_mat[:3, :3]
        Q_enu = R_enu @ Q_xyz @ R_enu.T
        hdop = float(np.sqrt(Q_enu[0, 0] + Q_enu[1, 1]))
        vdop = float(np.sqrt(Q_enu[2, 2]))

        dop = {
            "gdop": gdop,
            "pdop": pdop,
            "hdop": hdop,
            "vdop": vdop,
            "tdop": tdop,
        }

        return xyz, dt, dop, sigma0_sq

    # ------------------------------------------------------------------
    # SP3 precise position interpolation
    # ------------------------------------------------------------------

    @staticmethod
    def _sp3_satellite_position(
        t: pd.Timestamp, sp3_group: pd.DataFrame
    ) -> Optional[np.ndarray]:
        """
        Интерполирует координаты спутника из SP3 записей на момент t
        полиномом Лагранжа 9-го порядка по симметричным узлам (IGS standard).

        Реализация на центрированной шкале времени: узлы t_k преобразуются
        в дельты Δt_k = t_k − t (величины порядка ±450 с), что исключает
        потерю значимости float64 на абсолютных POSIX-метках (~10⁹ с).
        """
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

        order = 9
        half = order // 2
        lo = idx - half
        hi = idx + half + 1
        if lo < 0:
            lo = 0
            hi = min(order + 1, len(times))
        if hi > len(times):
            hi = len(times)
            lo = max(0, hi - order - 1)
        node_indices = np.arange(lo, hi)

        dt_k = (times[node_indices] - t_ord) / np.timedelta64(1, 's')

        if dt_k[0] > 900 or dt_k[-1] < -900:
            logger.warning(
                "SP3: t=%s выходит за границы эфемерид более чем на 15 мин — "
                "экстраполяция запрещена.", t,
            )
            return None

        tol_s = 1e-9
        for k, dk in enumerate(dt_k):
            if abs(dk) < tol_s:
                j = node_indices[k]
                return np.array([x_vals[j], y_vals[j], z_vals[j]])

        from scipy.interpolate import BarycentricInterpolator

        x = float(BarycentricInterpolator(dt_k, x_vals[node_indices])(0.0))
        y = float(BarycentricInterpolator(dt_k, y_vals[node_indices])(0.0))
        z = float(BarycentricInterpolator(dt_k, z_vals[node_indices])(0.0))
        return np.array([x, y, z])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_approx(row: pd.Series) -> tuple[float, float, float]:
        """Извлекает опорные координаты из строки DataFrame."""
        x = row.get("approx_x", 0.0)
        y = row.get("approx_y", 0.0)
        z = row.get("approx_z", 0.0)
        if pd.isna(x) or x == 0.0:
            return (0.0, 0.0, 0.0)
        return (float(x), float(y), float(z))