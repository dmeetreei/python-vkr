"""
Модуль визуализации и экспорта результатов обработки ГНСС-данных.

Строит графики и генерирует PDF-отчёт.
Стили визуализации централизованы в dataclass-конфигурации PlotConfig.
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules.exceptions import ReportGenerationError

logger = logging.getLogger(__name__)


@dataclass
class PlotConfig:
    """Централизованная конфигурация стилей графиков."""
    figure_dpi: int = 150
    figure_size: tuple = (12, 7)
    scatter_alpha: float = 0.35
    scatter_size: float = 4.0
    line_width: float = 1.2
    grid_alpha: float = 0.3
    raw_color: str = "red"
    filtered_color: str = "blue"
    filter_colors: dict = field(default_factory=lambda: {
        "moving_average": "#1f77b4",
        "median": "#ff7f0e",
        "savitzky_golay": "#2ca02c",
        "adaptive": "#d62728",
    })
    max_points_default: int = 200  # макс. точек для plot_filter_comparison
    dop_colors: dict = field(default_factory=lambda: {
        "GDOP": "black",
        "PDOP": "blue",
        "HDOP": "green",
        "VDOP": "red",
    })


class GnssVisualizer:
    """
    Построение графиков и экспорт результатов.

    Стили управляются через PlotConfig (можно заменить при инициализации).
    """

    def __init__(
        self,
        output_dir: str = "output",
        config: Optional[PlotConfig] = None,
    ):
        # Установка неинтерактивного бэкенда при инициализации,
        # чтобы избежать побочного эффекта при импорте модуля
        matplotlib.use("Agg")

        self.output_dir = output_dir
        self.config = config or PlotConfig()
        try:
            os.makedirs(self.output_dir, exist_ok=True)
        except OSError as e:
            raise ReportGenerationError(
                f"Не удалось создать директорию вывода {output_dir}: {e}"
            ) from e

    def _save_and_close(self, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        plt.tight_layout()
        plt.savefig(path, dpi=self.config.figure_dpi, bbox_inches="tight")
        plt.close()
        logger.info("График сохранён: %s", path)
        return path

    # ------------------------------------------------------------------
    # Графики
    # ------------------------------------------------------------------

    def plot_trajectory_comparison(
        self,
        df_raw: pd.DataFrame,
        df_filtered: pd.DataFrame,
        x_col: str = "X",
        y_col: str = "Y",
        title: str = "Сравнение траекторий (план XY)",
    ) -> str:
        """2D-план XY: сырые точки + отфильтрованная линия."""
        fig, ax = plt.subplots(figsize=self.config.figure_size)
        cfg = self.config

        if x_col not in df_raw.columns or y_col not in df_raw.columns:
            raise ReportGenerationError(
                f"Колонки {x_col}/{y_col} не найдены в данных для траектории"
            )

        ax.scatter(
            df_raw[x_col], df_raw[y_col],
            c=cfg.raw_color, alpha=cfg.scatter_alpha,
            s=cfg.scatter_size, label="Raw",
        )
        valid = df_filtered[[x_col, y_col]].dropna()
        if valid.empty:
            logger.warning("Нет валидных точек для траектории (все NaN)")
        else:
            ax.plot(
                valid[x_col], valid[y_col],
                c=cfg.filtered_color, linewidth=cfg.line_width, label="Filtered",
            )
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=cfg.grid_alpha)
        ax.set_aspect("equal")

        return self._save_and_close("trajectory_comparison.png")

    def plot_error_time_series(
        self,
        df: pd.DataFrame,
        col: str = "X",
        reference: Optional[float] = None,
        title: str = "Временной ряд координаты (центрированный)",
    ) -> str:
        """
        Временной ряд координаты, центрированный относительно среднего или референса.

        Если reference не задан, используется среднее по колонке.
        """
        if col not in df.columns:
            raise ReportGenerationError(
                f"Колонка {col} не найдена в данных для временного ряда"
            )

        fig, ax = plt.subplots(figsize=self.config.figure_size)
        cfg = self.config

        if "time" in df.columns:
            x_axis = df["time"]
        else:
            x_axis = np.arange(len(df))

        vals = df[col].to_numpy(dtype=float)
        center = reference if reference is not None else np.nanmean(vals)
        centered = vals - center

        ax.plot(
            x_axis, centered,
            c=cfg.raw_color, alpha=0.8, linewidth=0.6,
        )
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.set_xlabel("Время" if "time" in df.columns else "Эпоха")
        ax.set_ylabel(f"{col} − среднее, м")
        ax.set_title(title)
        ax.grid(alpha=cfg.grid_alpha)

        return self._save_and_close("error_time_series.png")

    def plot_filter_comparison(
        self,
        filter_results: dict,
        df_raw: pd.DataFrame,
        x_col: str = "X",
        y_col: str = "Y",
        z_col: str = "Z",
        max_points: Optional[int] = None,
        title: str = "Сравнение фильтров",
    ) -> str:
        """Сравнение фильтров: первые max_points точек по X/Y/Z."""
        if max_points is None:
            max_points = self.config.max_points_default

        cfg = self.config
        fig, axes = plt.subplots(3, 1, figsize=(cfg.figure_size[0], 14), sharex=True)

        cols = [x_col, y_col, z_col]
        for ax_idx, (ax, col) in enumerate(zip(axes, cols)):
            if col not in df_raw.columns:
                logger.warning("Колонка %s не найдена — пропуск панели сравнения", col)
                continue

            raw_slice = df_raw[col].iloc[:max_points]
            ax.plot(
                range(len(raw_slice)), raw_slice,
                c=cfg.raw_color, alpha=0.5, linewidth=0.8, label="Raw",
            )
            for filt_name, filt_data in filter_results.items():
                if isinstance(filt_data, pd.DataFrame):
                    df_f = filt_data
                elif hasattr(filt_data, 'df_filtered'):
                    df_f = filt_data.df_filtered
                else:
                    continue
                if col not in df_f.columns:
                    continue
                filt_slice = df_f[col].iloc[:max_points]
                ax.plot(
                    range(len(filt_slice)), filt_slice,
                    c=cfg.filter_colors.get(filt_name, "black"),
                    linewidth=cfg.line_width, label=filt_name, alpha=0.85,
                )
            ax.set_ylabel(f"{col}, м")
            ax.grid(alpha=cfg.grid_alpha)
            if ax_idx == 0:
                ax.legend(loc="upper right", fontsize=8)

        axes[-1].set_xlabel("Эпоха")
        fig.suptitle(title)
        return self._save_and_close("filter_comparison.png")

    def plot_3d_trajectory(
        self,
        df_raw: pd.DataFrame,
        df_filtered: pd.DataFrame,
        x_col: str = "X",
        y_col: str = "Y",
        z_col: str = "Z",
        title: str = "Траектория (3D ECEF)",
    ) -> str:
        """3D-траектория: сырые точки + отфильтрованная линия."""
        fig = plt.figure(figsize=self.config.figure_size)
        ax = fig.add_subplot(111, projection='3d')
        cfg = self.config

        for col in [x_col, y_col, z_col]:
            if col not in df_raw.columns:
                raise ReportGenerationError(
                    f"Колонка {col} не найдена в данных для 3D-траектории"
                )

        ax.scatter(
            df_raw[x_col], df_raw[y_col], df_raw[z_col],
            c=cfg.raw_color, alpha=cfg.scatter_alpha, s=cfg.scatter_size,
        )
        valid = df_filtered[[x_col, y_col, z_col]].dropna()
        if valid.empty:
            logger.warning("Нет валидных точек для 3D-траектории")
        else:
            ax.plot(
                valid[x_col], valid[y_col], valid[z_col],
                c=cfg.filtered_color, linewidth=cfg.line_width,
            )
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.set_zlabel("Z, м")
        ax.set_title(title)

        return self._save_and_close("trajectory_3d.png")

    def plot_dop(
        self, df: pd.DataFrame, title: str = "DOP во времени"
    ) -> str:
        """График GDOP/PDOP/HDOP/VDOP во времени."""
        fig, ax = plt.subplots(figsize=self.config.figure_size)
        cfg = self.config

        if "time" in df.columns:
            x = df["time"]
        else:
            x = np.arange(len(df))

        for dop_type, color in cfg.dop_colors.items():
            col_name = dop_type.lower()
            if col_name in df.columns:
                ax.plot(
                    x, df[col_name].dropna(),
                    c=color, linewidth=cfg.line_width, label=dop_type,
                    alpha=0.8,
                )

        ax.set_xlabel("Время" if "time" in df.columns else "Эпоха")
        ax.set_ylabel("DOP")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=cfg.grid_alpha)

        return self._save_and_close("dop_time_series.png")

    def plot_skyplot(
        self,
        df: pd.DataFrame,
        title: str = "Skyplot (азимут / угол возвышения)",
    ) -> str:
        """
        Полярная диаграмма: азимут (угол) + угол возвышения (радиус).
        Строит все точки для всех спутников, а не усреднённые значения.
        """
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(10, 10))
        cfg = self.config

        az_cols = sorted([c for c in df.columns if c.startswith("azimuth_")])
        el_cols = sorted([c for c in df.columns if c.startswith("elevation_")])

        if az_cols and el_cols:
            # Приводим к длинному формату: все пары (время, спутник)
            az_all_flat = df[az_cols].to_numpy().ravel()
            el_all_flat = df[el_cols].to_numpy().ravel()
            valid = ~np.isnan(az_all_flat) & ~np.isnan(el_all_flat)
            az_valid = az_all_flat[valid]
            el_valid = el_all_flat[valid]

            if len(az_valid) > 0:
                ax.scatter(
                    np.radians(az_valid), 90 - el_valid,
                    c=cfg.filtered_color, alpha=0.6, s=20,
                )
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_ylim(0, 90)
            ax.set_yticks([0, 30, 60, 90])
            ax.set_yticklabels(["90°", "60°", "30°", "0°"])
            ax.set_title(title)
        else:
            logger.warning("Skyplot: нет колонок azimuth_*/elevation_* — график пуст")

        return self._save_and_close("skyplot.png")

    def plot_statistics_bar(
        self,
        stats: dict,
        title: str = "Статистика фильтрации",
    ) -> str:
        """Столбчатая диаграмма: СКО по X/Y/Z и Precision 3D RMS."""
        fig, ax = plt.subplots(figsize=(10, 6))

        categories = ["σ X, м", "σ Y, м", "σ Z, м", "Precision 3D RMS, м"]
        values = []
        for key in ["sigma_x", "sigma_y", "sigma_z", "precision_rms_3d"]:
            if key not in stats:
                logger.warning("Ключ '%s' отсутствует в статистиках", key)
                values.append(0)
            else:
                values.append(stats[key])

        ax.bar(categories, values, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
        ax.set_ylabel("Метры")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        return self._save_and_close("statistics_bar.png")

    # ------------------------------------------------------------------
    # Экспорт CSV
    # ------------------------------------------------------------------

    def export_csv(
        self, df: pd.DataFrame, filename: str = "processed_coordinates.csv"
    ) -> str:
        """Экспорт DataFrame в CSV."""
        path = os.path.join(self.output_dir, filename)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("CSV экспортирован: %s", path)
        return path

    # ------------------------------------------------------------------
    # Генерация PDF-отчёта
    # ------------------------------------------------------------------

    def generate_pdf_report(
        self,
        stats: dict,
        image_paths: list[str],
        report_title: str = "Отчёт обработки ГНСС-данных",
        filename: str = "gnss_report.pdf",
    ) -> str:
        """
        Генерирует PDF-отчёт через fpdf2 с поддержкой кириллицы (DejaVu).

        Parameters
        ----------
        stats : dict
            Статистики (sigma_x, sigma_y, sigma_z, precision_rms_3d,
            accuracy_rms_3d, reduction_pct, time_sec).
        image_paths : list[str]
            Пути к PNG-графикам для вставки.
        report_title : str
            Заголовок отчёта.
        filename : str
            Имя выходного файла.

        Returns
        -------
        str
            Путь к созданному PDF.

        Raises
        ------
        ImportError
            Если fpdf2 не установлен.
        ReportGenerationError
            При ошибках создания PDF.
        """
        try:
            from fpdf import FPDF
        except ImportError as e:
            raise ReportGenerationError(
                "fpdf2 не установлен. Установите: pip install fpdf2"
            ) from e

        pdf = FPDF()
        pdf.add_page()

        # Unicode-шрифт для кириллицы (DejaVu Sans из matplotlib)
        import matplotlib.font_manager as fm
        font_path = fm.findfont("DejaVu Sans", fallback_to_default=False)
        if not font_path or not os.path.isfile(font_path):
            raise ReportGenerationError(
                "Unicode-шрифт DejaVu Sans не найден. "
                "Убедитесь, что matplotlib установлен."
            )
        font_dir = os.path.dirname(font_path)
        bold_path = os.path.join(font_dir, "DejaVuSans-Bold.ttf")
        pdf.add_font("DejaVu", "", font_path, uni=True)
        pdf.add_font("DejaVu", "B", bold_path if os.path.isfile(bold_path) else font_path, uni=True)
        font_name = "DejaVu"

        # Заголовок
        pdf.set_font(font_name, "B", 16)
        pdf.cell(0, 12, report_title, ln=True, align="C")
        pdf.ln(6)

        # Дата
        pdf.set_font(font_name, "", 10)
        pdf.cell(0, 8, f"Дата генерации: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.ln(4)

        # Статистики
        pdf.set_font(font_name, "B", 12)
        pdf.cell(0, 8, "Статистики фильтрации", ln=True)
        pdf.set_font(font_name, "", 10)

        stat_rows = [
            ("СКО X, м", stats.get("sigma_x", "—")),
            ("СКО Y, м", stats.get("sigma_y", "—")),
            ("СКО Z, м", stats.get("sigma_z", "—")),
            ("Precision 3D RMS, м", stats.get("precision_rms_3d", "—")),
            ("Accuracy 3D RMS, м", stats.get("accuracy_rms_3d", "—")),
            ("Снижение разброса, %", stats.get("reduction_pct", "—")),
            ("Время обработки, с", stats.get("time_sec", "—")),
        ]
        for label, value in stat_rows:
            if value != "—" and isinstance(value, float):
                pdf.cell(0, 6, f"{label}: {value:.3f}", ln=True)
            else:
                pdf.cell(0, 6, f"{label}: {value}", ln=True)
        pdf.ln(4)

        # Графики
        for img_path in image_paths:
            if os.path.isfile(img_path):
                pdf.add_page()
                pdf.set_font(font_name, "B", 11)
                pdf.cell(0, 8, os.path.basename(img_path), ln=True)
                pdf.ln(2)
                try:
                    pdf.image(img_path, x=10, w=190)
                except (OSError, ValueError, RuntimeError) as img_err:
                    logger.warning(
                        "Ошибка вставки изображения %s: %s", img_path, img_err,
                    )
                    pdf.set_font(font_name, "I", 9)
                    pdf.cell(
                        0, 8,
                        f"[Ошибка вставки изображения: {img_err}]",
                        ln=True,
                    )

        path = os.path.join(self.output_dir, filename)
        try:
            pdf.output(path)
            logger.info("PDF-отчёт сохранён: %s", path)
            return path
        except OSError as e:
            raise ReportGenerationError(
                f"Ошибка записи PDF-файла {path}: {e}"
            ) from e