"""
SppSolver — оркестратор решения SPP.

Объединяет:
  - EphemerisCalculator (эфемериды)
  - HatchFilter (сглаживание кода фазой)
  - WLSSolver (взвешенный МНК)
  - _azimuth_elevation (геометрия)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from modules.constants import CONST
from modules.exceptions import NoEphemerisError, SppConvergenceError
from modules.spp.ephemeris import EphemerisCalculator
from modules.spp.hatch import HatchFilter
from modules.spp.wls import WLSSolver, _azimuth_elevation

logger = logging.getLogger(__name__)


class SppSolver:
    """
    Решатель SPP по кодовым псевдодальностям.

    Принимает DataFrame измерений и DataFrame эфемерид, решает
    навигационную задачу для каждой эпохи методом взвешенного МНК
    через сингулярное разложение (SVD).
    """

    def __init__(
        self,
        max_iter: int = 10,
        tol: float = 1e-4,
        elev_mask: float = 10.0,
        use_weighted: bool = True,
    ):
        self.elev_mask = elev_mask
        self._wls_solver = WLSSolver(
            max_iter=max_iter,
            tol=tol,
            elev_mask_rad=np.radians(elev_mask),
            use_weighted=use_weighted,
        )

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

        Returns
        -------
        pd.DataFrame с колонками: time, X, Y, Z, dt, gdop, pdop, hdop, vdop,
        tdop, n_sats, sigma0_sq, azimuth_<prn>, elevation_<prn>.
        """
        logger.info(
            "SPP: obs_type=%s, iono_free=%s, hatch_smooth=%s, elev_mask=%.0f°",
            obs_type, iono_free, hatch_smooth, self.elev_mask,
        )

        use_sp3 = sp3_df is not None and not sp3_df.empty
        eph_empty = eph_df is None or eph_df.empty
        if eph_empty and not use_sp3:
            raise NoEphemerisError(
                "Нет эфемерид — SPP невозможен. Укажите --nav-file или --sp3."
            )

        # Hatch-фильтр
        if hatch_smooth:
            hatch = HatchFilter(code_type=obs_type)
            obs_df = hatch.apply(obs_df)

        # Эфемериды
        eph_calc = EphemerisCalculator(sp3_df if use_sp3 else eph_df)

        obs_by_time = obs_df.groupby("time", sort=False)
        results = []

        for t, group in obs_by_time:
            row = group.iloc[0]
            measurements = self._collect_measurements(row, obs_type, iono_free)
            if len(measurements) < 4:
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            approx = self._get_approx(row)

            sat_info = []
            for m in measurements:
                prn = m["prn"]
                if prn not in eph_calc:
                    continue

                sat_pos = eph_calc.get_position(t, prn)
                if sat_pos is None:
                    continue

                if approx is None or approx == (0.0, 0.0, 0.0):
                    logger.warning(
                        "SppSolver: APPROX POSITION XYZ не задан — пропуск спутника %s", prn
                    )
                    continue
                azimuth, elevation = _azimuth_elevation(sat_pos, approx)
                if elevation < self.elev_mask:
                    continue

                # Поправка часов спутника
                pseudorange_corr = m["pseudorange"]
                if use_sp3:
                    sp3_clock = eph_calc.get_sp3_clock(t, prn)
                    if sp3_clock is not None:
                        pseudorange_corr -= CONST.C * float(sp3_clock)
                else:
                    sat_clk = eph_calc.get_sat_clock_correction(t, prn)
                    if sat_clk is not None:
                        pseudorange_corr -= CONST.C * float(sat_clk)

                sat_info.append({
                    "prn": prn,
                    "sat_pos": sat_pos,
                    "pseudorange": pseudorange_corr,
                    "elevation": elevation,
                    "azimuth": azimuth,
                })

            if len(sat_info) < 4:
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            sat_positions = np.array([si["sat_pos"] for si in sat_info])
            pseudoranges = np.array([si["pseudorange"] for si in sat_info])
            elev_deg = np.array([si["elevation"] for si in sat_info])

            try:
                xyz, dt, dop, sigma0_sq = self._wls_solver.solve(
                    approx, sat_positions, pseudoranges, elev_deg,
                )
            except SppConvergenceError:
                logger.warning(
                    "SppSolver: WLS не сошёлся (t=%s). APPROX POSITION XYZ некорректен.", t
                )
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            if xyz is None:
                results.append({"time": t, "X": np.nan, "Y": np.nan, "Z": np.nan})
                continue

            rec = {
                "time": t,
                "X": xyz[0],
                "Y": xyz[1],
                "Z": xyz[2],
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

    @staticmethod
    def _collect_measurements(row, obs_type, iono_free):
        measurements = []
        code_cols = [c for c in row.index if c.startswith(f"{obs_type}_")]
        for col in code_cols:
            val = row[col]
            if pd.isna(val):
                continue
            prn = col[len(obs_type) + 1:]
            meas = {"prn": prn, "pseudorange": float(val)}

            if iono_free:
                p2_col = f"P2_{prn}"
                if obs_type == "P1" and p2_col in row.index and not pd.isna(row[p2_col]):
                    p1 = val
                    p2 = row[p2_col]
                    f1, f2 = CONST.F1, CONST.F2
                    meas["pseudorange"] = float(
                        (f1 ** 2 * p1 - f2 ** 2 * p2) / (f1 ** 2 - f2 ** 2)
                    )
                else:
                    logger.warning(
                        "Iono-free: P2 отсутствует для PRN=%s (obs_type=%s) — спутник исключён",
                        prn, obs_type,
                    )
                    continue
            measurements.append(meas)
        return measurements

    @staticmethod
    def _get_approx(row):
        x = row.get("approx_x", 0.0)
        y = row.get("approx_y", 0.0)
        z = row.get("approx_z", 0.0)
        if pd.isna(x) or x == 0.0:
            return (0.0, 0.0, 0.0)
        return (float(x), float(y), float(z))