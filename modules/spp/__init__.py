"""
Пакет modules.spp — Single Point Positioning.

Разделён на модули по принципу единственной ответственности (SRP):
  - hatch      — Hatch-фильтр (сглаживание кода фазой)
  - ephemeris  — расчёт координат спутников (Kepler, SP3)
  - sagnac     — коррекция Sagnac-эффекта
  - wls        — взвешенный МНК через сингулярное разложение (SVD)
  - solver     — оркестратор SPP (точка входа)
"""

from modules.spp.solver import SppSolver

__all__ = ["SppSolver"]