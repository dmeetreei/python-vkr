"""
Коррекция Сагнака (Sagnac effect) — учёт вращения Земли
за время распространения сигнала от спутника к приёмнику.
"""

import numpy as np

from modules.constants import CONST


class SagnacCorrector:
    """
    Коррекция Sagnac-эффекта.

    Вращение Земли за время распространения сигнала (~0.07 с)
    смещает спутник в ECEF на величину порядка 30 м.
    """

    @staticmethod
    def apply_single(
        sat_pos: np.ndarray,
        rec_pos: np.ndarray,
    ) -> np.ndarray:
        """
        Коррекция для одного спутника.

        Parameters
        ----------
        sat_pos : (3,) ndarray
            Координаты спутника в ECEF.
        rec_pos : (3,) ndarray
            Координаты приёмника в ECEF.

        Returns
        -------
        (3,) ndarray — скорректированные координаты спутника.
        """
        dist = np.sqrt(np.sum((sat_pos - rec_pos) ** 2))
        travel_time = dist / CONST.C
        angle = CONST.WGS84_OMEGADOT_E * travel_time
        rot = np.array([
            [np.cos(angle),  np.sin(angle), 0],
            [-np.sin(angle), np.cos(angle), 0],
            [0,              0,             1],
        ])
        return rot @ sat_pos

    @staticmethod
    def apply_vector(
        sat_positions: np.ndarray,
        rec_pos: np.ndarray,
    ) -> np.ndarray:
        """
        Векторизованная поправка Сагнака для массива спутников.

        Parameters
        ----------
        sat_positions : (n, 3) ndarray
        rec_pos : (3,) ndarray

        Returns
        -------
        (n, 3) ndarray
        """
        diffs = sat_positions - rec_pos
        dists = np.linalg.norm(diffs, axis=1)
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