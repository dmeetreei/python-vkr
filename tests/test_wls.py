"""
Тесты взвешенного МНК (WLSSolver) через SVD.
"""

import numpy as np
import pytest
from modules.spp.wls import WLSSolver
from modules.exceptions import SppConvergenceError


class TestWlsSolver:
    """Проверка WLSSolver на синтетических данных."""

    def test_insufficient_satellites(self):
        """Менее 4 спутников — возвращает None."""
        solver = WLSSolver()
        approx = (2845456.0, 2160954.0, 5265993.0)
        sat_pos = np.array([
            [2645456.0, 2160954.0, 5265993.0],
            [2745456.0, 2260954.0, 5365993.0],
            [2845456.0, 2060954.0, 5165993.0],
        ])
        pseudoranges = np.array([21000000.0, 21500000.0, 22000000.0])
        elev_deg = np.array([45.0, 60.0, 30.0])

        xyz, dt, dop, sigma0 = solver.solve(approx, sat_pos, pseudoranges, elev_deg)
        assert xyz is None

    def test_no_approx_position_raises(self):
        """При норме приближения < 1e6 выбрасывается SppConvergenceError."""
        solver = WLSSolver()
        approx = (0.0, 0.0, 0.0)
        sat_pos = np.array([
            [2645456.0, 2160954.0, 5265993.0],
            [2745456.0, 2260954.0, 5365993.0],
            [2845456.0, 2060954.0, 5165993.0],
            [2945456.0, 1960954.0, 5065993.0],
        ])
        pseudoranges = np.array([21000000.0, 21500000.0, 22000000.0, 22500000.0])
        elev_deg = np.array([45.0, 60.0, 30.0, 75.0])

        with pytest.raises(SppConvergenceError, match="APPROX POSITION XYZ"):
            solver.solve(approx, sat_pos, pseudoranges, elev_deg)

    def test_synthetic_noiseless_solution(self):
        """На синтетике без шума восстанавливает точные координаты."""
        solver = WLSSolver(max_iter=20)
        true_xyz = np.array([2845456.0, 2160954.0, 5265993.0])
        true_dt = 1e-7  # часы в метрах: c * 1e-7 ≈ 30 м

        # Генерируем 6 спутников в случайных позициях
        rng = np.random.default_rng(123)
        sat_positions = rng.uniform(-20000000, 20000000, size=(6, 3))
        # Псевдодальности = реальные расстояния + часы (без шума)
        dists = np.linalg.norm(sat_positions - true_xyz, axis=1)
        pseudoranges = dists + true_dt
        elev_deg = np.full(6, 45.0)

        xyz, dt, dop, sigma0 = solver.solve(
            tuple(true_xyz), sat_positions, pseudoranges, elev_deg
        )

        assert xyz is not None
        assert np.allclose(xyz, true_xyz, atol=1e-6, rtol=0.0), \
            f"xyz={xyz}, true={true_xyz}, diff={np.linalg.norm(xyz - true_xyz):.3e} м"
        # dt должен быть близок к true_dt
        assert dt is not None
        assert abs(dt - true_dt) < 1e-6, \
            f"dt={dt}, true_dt={true_dt}, diff={abs(dt - true_dt):.3e} м"
        # sigma0_sq должен быть близок к 0 (синтетика без шума)
        assert sigma0 is not None
        assert sigma0 < 1e-10, \
            f"sigma0_sq={sigma0} — невязка аномально велика для безошибочной синтетики"

    def test_dop_finite_and_positive(self):
        """DOP конечны и положительны при достаточном числе спутников."""
        solver = WLSSolver()
        true_xyz = (2845456.0, 2160954.0, 5265993.0)
        rng = np.random.default_rng(456)
        sat_positions = rng.uniform(-20000000, 20000000, size=(8, 3))
        dists = np.linalg.norm(sat_positions - np.array(true_xyz), axis=1)
        pseudoranges = dists + 30.0
        elev_deg = np.full(8, 60.0)

        xyz, dt, dop, sigma0 = solver.solve(true_xyz, sat_positions, pseudoranges, elev_deg)

        assert dop is not None
        assert dop["gdop"] > 0
        assert dop["pdop"] > 0
        assert dop["hdop"] > 0
        assert dop["vdop"] > 0
        assert dop["tdop"] > 0
        assert np.isfinite(dop["gdop"])