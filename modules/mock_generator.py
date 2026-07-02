"""
Генератор синтетических ГНСС-данных для тестирования и верификации.

Генерирует координатные ряды с аддитивным гауссовским шумом
(независимые компоненты по X, Y, Z) и синусоидальным дрейфом.

Модель шума (исключительно для верификации генератора, не для
оценки реальной точности ГНСС-позиционирования):
    σ ∝ 1 / √n_sat

Реальная точность ГНСС определяется геометрическим фактором DOP
и не может быть оценена только по числу спутников.
"""

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Период синусоидального дрейфа (в эпохах)
_DRIFT_PERIOD = 50.0

# Фиксированная опорная дата для воспроизводимости
_DEFAULT_START_TIME = datetime(2026, 1, 1, 0, 0, 0)


def generate_mock_data(
    num_epochs: int = 500,
    seed: int = 42,
    true_x: float = 2845456.0,
    true_y: float = 2160954.0,
    true_z: float = 5265993.0,
    drift_amplitude: float = 1.5,
    sigma_xy_base: float = 3.0,
    sigma_z_base: float = 4.5,
    start_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Векторизованная генерация синтетических координат.

    Parameters
    ----------
    num_epochs : int
        Число эпох.
    seed : int
        Начальное значение ГПСЧ для воспроизводимости.
    true_x, true_y, true_z : float
        Истинные координаты приёмника в ECEF, м.
    drift_amplitude : float
        Амплитуда синусоидального дрейфа, м.
    sigma_xy_base : float
        Базовое СКО горизонтального шума, м.
    sigma_z_base : float
        Базовое СКО вертикального шума, м.
    start_time : datetime or None
        Метка времени первой эпохи. Если None — используется
        фиксированная дата (2026-01-01 00:00:00) для воспроизводимости.

    Returns
    -------
    pd.DataFrame
        Колонки: time, X_raw, Y_raw, Z_raw, sat_count,
                 approx_x, approx_y, approx_z.
    """
    if num_epochs < 1:
        raise ValueError(f"num_epochs должен быть >= 1, получено {num_epochs}")
    if sigma_xy_base < 0:
        raise ValueError(f"sigma_xy_base должен быть >= 0, получено {sigma_xy_base}")
    if sigma_z_base < 0:
        raise ValueError(f"sigma_z_base должен быть >= 0, получено {sigma_z_base}")

    if start_time is None:
        start_time = _DEFAULT_START_TIME

    rng = np.random.default_rng(seed)

    # Временные метки — векторизованно через pd.date_range
    time_index = pd.date_range(
        start=start_time, periods=num_epochs, freq='s'
    )

    # Число спутников: случайное целое от 7 до 12 (типичные значения)
    nsat_arr = rng.integers(7, 13, size=num_epochs)

    # Уровень шума зависит от числа спутников: σ ∝ 1/√n_sat
    sigma_factor = 1.0 / np.sqrt(nsat_arr)

    sigma_x = sigma_xy_base * sigma_factor
    sigma_y = sigma_xy_base * sigma_factor
    sigma_z = sigma_z_base * sigma_factor

    # Независимые компоненты шума по каждой оси
    noise_x = rng.normal(0, 1, size=num_epochs) * sigma_x
    noise_y = rng.normal(0, 1, size=num_epochs) * sigma_y
    noise_z = rng.normal(0, 1, size=num_epochs) * sigma_z

    # Синусоидальный дрейф
    t_epochs = np.arange(num_epochs)
    drift = drift_amplitude * np.sin(2 * np.pi * t_epochs / _DRIFT_PERIOD)

    df = pd.DataFrame({
        "time": time_index,
        "X_raw": true_x + noise_x + drift,
        "Y_raw": true_y + noise_y + drift,
        "Z_raw": true_z + noise_z + drift,
        "sat_count": nsat_arr,
        "approx_x": true_x,
        "approx_y": true_y,
        "approx_z": true_z,
    })

    logger.info(
        "Сгенерированы синтетические данные: %d эпох, σ_xy=%.1f м, σ_z=%.1f м",
        num_epochs, sigma_xy_base, sigma_z_base,
    )
    return df


def generate_coords_from_epochs(
    epochs: list[dict],
    approx_xyz: Optional[tuple[float, float, float]] = None,
    sigma_xy_base: float = 3.0,
    sigma_z_base: float = 4.5,
    drift_amplitude: float = 1.5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Генерирует синтетические координаты на основе списка эпох RINEX.

    Использует временные метки и число спутников из реального файла,
    но координаты генерирует синтетически (независимые шумы X/Y/Z).

    Parameters
    ----------
    epochs : list[dict]
        Список словарей эпох (из RinexReader).
    approx_xyz : tuple or None
        Опорные координаты из заголовка RINEX.
    sigma_xy_base : float
        Базовое СКО горизонтального шума, м.
    sigma_z_base : float
        Базовое СКО вертикального шума, м.
    drift_amplitude : float
        Амплитуда синусоидального дрейфа, м.
    seed : int
        Начальное значение ГПСЧ.

    Returns
    -------
    pd.DataFrame
        Колонки: time, X_raw, Y_raw, Z_raw, sat_count,
                 approx_x, approx_y, approx_z.
    """
    if approx_xyz is None:
        approx_xyz = (2845456.0, 2160954.0, 5265993.0)

    rng = np.random.default_rng(seed)

    num_epochs = len(epochs)
    times = np.array([ep["time"] for ep in epochs], dtype='datetime64[ns]')
    nsat_arr = np.array([ep["nsat"] for ep in epochs], dtype=int)

    sigma_factor = 1.0 / np.sqrt(np.maximum(nsat_arr, 1))
    sigma_x = sigma_xy_base * sigma_factor
    sigma_y = sigma_xy_base * sigma_factor
    sigma_z = sigma_z_base * sigma_factor

    noise_x = rng.normal(0, 1, size=num_epochs) * sigma_x
    noise_y = rng.normal(0, 1, size=num_epochs) * sigma_y
    noise_z = rng.normal(0, 1, size=num_epochs) * sigma_z

    t_epochs = np.arange(num_epochs)
    drift = drift_amplitude * np.sin(2 * np.pi * t_epochs / _DRIFT_PERIOD)

    true_x, true_y, true_z = approx_xyz

    df = pd.DataFrame({
        "time": pd.to_datetime(times),
        "X_raw": true_x + noise_x + drift,
        "Y_raw": true_y + noise_y + drift,
        "Z_raw": true_z + noise_z + drift,
        "sat_count": nsat_arr,
        "approx_x": true_x,
        "approx_y": true_y,
        "approx_z": true_z,
    })

    logger.info(
        "Сгенерированы координаты из %d эпох RINEX: σ_xy=%.1f м, σ_z=%.1f м",
        num_epochs, sigma_xy_base, sigma_z_base,
    )
    return df