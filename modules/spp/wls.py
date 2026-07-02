"""
WLS-решатель (Weighted Least Squares) для одной эпохи SPP.

Решение через сингулярное разложение (SVD) — scipy.linalg.lstsq (gelsd).
Ранг определяется по сингулярным числам (rank ≥ 4).
Апостериорная дисперсия единицы веса σ̂₀² вычисляется через невязки b - A·Δ.
Матрица DOP вычисляется из ковариационной матрицы (AᵀA)⁻¹.

Сборка матриц H, y, w полностью векторизована (без циклов for).
"""

import logging
from typing import Optional

import numpy as np
from scipy.linalg import lstsq, solve_triangular

from modules.constants import CONST
from modules.spp.sagnac import SagnacCorrector
from modules.exceptions import SppConvergenceError

logger = logging.getLogger(__name__)


class WLSSolver:
    """
    Weighted Least Squares для одной эпохи.

    Решает систему линеаризованных уравнений псевдодальности:
        H · Δ = y
    с весами w_i = sin²(elev_i), используя сингулярное разложение (SVD)
    через scipy.linalg.lstsq.

    Математика (соответствует РПЗ, раздел 1.1.2):
        A = √W · H          — взвешенная матрица плана
        b = √W · y           — взвешенный вектор невязок
        Δ = argmin ||A·Δ - b||₂  — решение через SVD (gelsd)
        Q = (AᵀA)⁻¹         — ковариационная матрица
        DOP = sqrt(diag(Q))  — факторы потери точности
    """

    def __init__(
        self,
        max_iter: int = 10,
        tol: float = 1e-4,
        elev_mask_rad: float = np.radians(10.0),
        use_weighted: bool = True,
    ):
        """
        Parameters
        ----------
        max_iter : int
            Максимальное число итераций.
        tol : float
            Допуск сходимости по норме поправки, м.
        elev_mask_rad : float
            Маска по углу возвышения, радианы.
        use_weighted : bool
            Использовать взвешенный МНК (вес ~ sin²(elev)).
        """
        self.max_iter = max_iter
        self.tol = tol
        self.elev_mask_rad = elev_mask_rad
        self.use_weighted = use_weighted

    def solve(
        self,
        approx: tuple[float, float, float],
        sat_positions: np.ndarray,
        pseudoranges: np.ndarray,
        elev_deg: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[float], Optional[dict], Optional[float]]:
        """
        Решает WLS для одной эпохи.

        Parameters
        ----------
        approx : (3,) tuple
            Априорные координаты приёмника (ECEF, м).
        sat_positions : (n, 3) ndarray
            Координаты спутников (ECEF, м).
        pseudoranges : (n,) ndarray
            Измеренные псевдодальности, м.
        elev_deg : (n,) ndarray
            Углы возвышения, градусы.

        Returns
        -------
        (xyz, dt, dop_dict, sigma0_sq)
        xyz : (3,) ndarray or None
        dt : float or None — поправка часов, м
        dop_dict : dict or None — gdop, pdop, hdop, vdop, tdop
        sigma0_sq : float or None — апостериорная дисперсия единицы веса
        """
        n_full = len(sat_positions)
        if n_full < 4:
            return None, None, None, None

        xyz = np.array(approx, dtype=float)
        if np.linalg.norm(xyz) < 1e6:
            raise SppConvergenceError(
                "APPROX POSITION XYZ отсутствует или некорректен. "
                "Требуется валидная опорная позиция для запуска WLS."
            )
        dt = 0.0

        elev_rad = np.radians(elev_deg)

        # Итеративный взвешенный МНК
        delta_prev = np.zeros(3)
        for iteration in range(self.max_iter):
            sat_rot = SagnacCorrector.apply_vector(sat_positions, xyz)
            diffs = sat_rot - xyz
            dists = np.linalg.norm(diffs, axis=1)

            # LOS: ∂R/∂x₀ = (x₀ − x_sat) / R = -(x_sat − x₀) / R
            los = -diffs / dists[:, None]

            H_full = np.column_stack([los, np.ones(n_full)])
            y_full = pseudoranges - dists - dt

            clipped_elev = np.maximum(elev_rad, self.elev_mask_rad)
            w_full = np.sin(clipped_elev) ** 2 if self.use_weighted else np.ones(n_full)

            keep = elev_rad >= self.elev_mask_rad
            if keep.sum() < 4:
                logger.warning(
                    "WLS: elev_mask=%.1f° → осталось %d < 4 спутников",
                    np.degrees(self.elev_mask_rad), keep.sum(),
                )
                return None, None, None, None

            H = H_full[keep, :]
            y_vec = y_full[keep]
            w = w_full[keep]

            sqrt_w = np.sqrt(w)
            A = sqrt_w[:, None] * H
            b = sqrt_w * y_vec

            # Решение через SVD (scipy.linalg.lstsq использует gelsd)
            delta, residues, rank, s = lstsq(A, b, cond=1e-12)

            if rank < 4:
                logger.warning(
                    "WLS: rank=%d < 4 (итерация %d, спутников %d). "
                    "Сингулярные числа: %s",
                    rank, iteration + 1, keep.sum(),
                    np.array2string(s, precision=2, suppress_small=True),
                )
                return None, None, None, None

            xyz = xyz + delta[:3]
            dt = dt + delta[3]

            delta_prev = delta[:3]
            if np.linalg.norm(delta[:3]) < self.tol:
                break

        # --- DOP & sigma0_sq ---
        sat_rot_final = SagnacCorrector.apply_vector(sat_positions, xyz)
        diffs_final = sat_rot_final - xyz
        dists_final = np.linalg.norm(diffs_final, axis=1)
        los_final = -diffs_final / dists_final[:, None]

        H_dop = np.column_stack([los_final, np.ones(n_full)])
        w_dop = np.sin(np.maximum(elev_rad, self.elev_mask_rad)) ** 2 if self.use_weighted else np.ones(n_full)

        keep_dop = elev_rad >= self.elev_mask_rad
        H_dop_masked = H_dop[keep_dop, :]
        w_dop_masked = w_dop[keep_dop]

        if H_dop_masked.shape[0] < 4:
            return xyz, dt, None, None

        sqrt_w_dop = np.sqrt(w_dop_masked)
        A_dop = sqrt_w_dop[:, None] * H_dop_masked

        # Ковариационная матрица через SVD: Q = (AᵀA)⁻¹
        try:
            # Используем lstsq для получения сингулярных чисел
            _, _, rank_dop, s_dop = lstsq(A_dop, np.ones(A_dop.shape[0]), cond=1e-12)
            # Q = V · Σ⁻² · Vᵀ, но проще через AᵀA
            # Для получения Q решаем A_dop @ Q_col_i = e_i через обратную подстановку
            # Альтернатива: Q = (A_dop.T @ A_dop)^(-1) через сингулярные числа
            U, s_arr, Vt = np.linalg.svd(A_dop, full_matrices=False)
            s_arr_inv = np.where(s_arr > 1e-12, 1.0 / s_arr, 0.0)
            Q_mat = Vt.T @ np.diag(s_arr_inv ** 2) @ Vt
        except np.linalg.LinAlgError as e:
            logger.warning("DOP: SVD-разложение не удалось: %s", e)
            return xyz, dt, None, None

        # Апостериорная невязка: пересчитываем модельную псевдодальность
        # на финальном решении и вычисляем v = sqrt(w) * (P_obs - P_model)
        rho_model = dists_final[keep_dop] + dt
        v_final = sqrt_w_dop * (pseudoranges[keep_dop] - rho_model)

        n_obs = len(v_final)
        sigma0_sq = float(
            (v_final @ v_final) / (n_obs - 4)
        ) if n_obs > 4 else np.nan

        gdop = float(np.sqrt(np.trace(Q_mat)))
        pdop = float(np.sqrt(Q_mat[0, 0] + Q_mat[1, 1] + Q_mat[2, 2]))
        tdop = float(np.sqrt(Q_mat[3, 3]))

        lat, lon, _ = _ecef_to_geodetic(xyz[0], xyz[1], xyz[2])
        sin_lat, cos_lat = np.sin(lat), np.cos(lat)
        sin_lon, cos_lon = np.sin(lon), np.cos(lon)
        R_enu = np.array([
            [-sin_lon,           cos_lon,          0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon,  cos_lat * sin_lon, sin_lat],
        ])
        Q_xyz = Q_mat[:3, :3]
        Q_enu = R_enu @ Q_xyz @ R_enu.T
        hdop = float(np.sqrt(max(Q_enu[0, 0] + Q_enu[1, 1], 0.0)))
        vdop = float(np.sqrt(max(Q_enu[2, 2], 0.0)))

        dop = {
            "gdop": gdop,
            "pdop": pdop,
            "hdop": hdop,
            "vdop": vdop,
            "tdop": tdop,
        }

        return xyz, dt, dop, sigma0_sq


def _azimuth_elevation(
    sat_pos: np.ndarray,
    rec_pos: tuple[float, float, float],
) -> tuple[float, float]:
    """Азимут и угол возвышения спутника (градусы)."""
    rx, ry, rz = rec_pos
    dx = sat_pos[0] - rx
    dy = sat_pos[1] - ry
    dz = sat_pos[2] - rz

    lat, lon, _ = _ecef_to_geodetic(rx, ry, rz)

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)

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


def _ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """ECEF XYZ → геодезические (lat, lon, h), WGS84."""
    lon = np.arctan2(y, x)
    e2 = CONST.WGS84_E2
    p = np.sqrt(x ** 2 + y ** 2)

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