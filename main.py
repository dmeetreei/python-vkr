"""
main.py — точка входа программного модуля статической обработки ГНСС-измерений.

Пайплайн:
  1. Получение данных (RINEX observation + navigation, или синтетические)
  2. SPP-решение (опционально: --spp)
  3. Hatch-фильтр (требует --spp; опционально: --hatch)
  4. Фильтрация координат (4 алгоритма)
  5. Отбраковка выбросов (--reject: mahalanobis, sigma, iqr)
  6. Расчёт статистик (precision, accuracy)
  7. Визуализация (PNG-графики, CSV, PDF-отчёт)
"""

import argparse
import logging
import os
import sys

from modules.reader import RinexReader
from modules.spp import SppSolver  # пакет modules/spp/
from modules.analyzer import GnssAnalyzer
from modules.reporter import GnssVisualizer, PlotConfig
from modules.mock_generator import generate_mock_data
from modules.exceptions import (
    GnssProcessingError,
    InputDataError,
    NoDataSourceError,
    NoEphemerisError,
    SppConvergenceError,
    ReportGenerationError,
)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Настройка логирования."""
    fmt = "%(asctime)s [%(levelname)-7s] %(name)s | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("main")


def positive_int(value: str) -> int:
    """Валидатор: положительное целое для argparse."""
    try:
        ivalue = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} — не целое число")
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"--mock должен быть >= 1, получено {ivalue}")
    return ivalue


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    p = argparse.ArgumentParser(
        description="Статическая обработка ГНСС-измерений в формате RINEX",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python main.py -f data/XXXX.26o -n data/brdc0320.26n --spp --hatch --filter moving_average --window 20 --reject mahalanobis
  python main.py --mock 1000 --seed 42 --filter adaptive --window 20
  python main.py                        # синтетика по умолчанию (500 эпох)
        """,
    )

    # Входные данные
    p.add_argument("-f", "--obs-file", help="Путь к RINEX observation-файлу")
    p.add_argument("-n", "--nav-file", help="Путь к RINEX navigation-файлу")
    p.add_argument("--sp3", help="Путь к SP3-файлу точных эфемерид")
    p.add_argument("--mock", type=positive_int, default=0,
                   help="Генерировать синтетические данные (N эпох, >= 1)")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed ГПСЧ для воспроизводимости")
    p.add_argument("--output-dir", default="output",
                   help="Директория для результатов (по умолчанию: output)")

    # Референсные координаты
    p.add_argument("--use-approx-as-reference", action="store_true",
                   help="Использовать APPROX POSITION XYZ как референс для accuracy")
    p.add_argument("--true-x", type=float, default=None,
                   help="Истинная X координата для accuracy (ECEF, м)")
    p.add_argument("--true-y", type=float, default=None,
                   help="Истинная Y координата для accuracy (ECEF, м)")
    p.add_argument("--true-z", type=float, default=None,
                   help="Истинная Z координата для accuracy (ECEF, м)")

    # SPP
    p.add_argument("--spp", action="store_true",
                   help="Выполнить SPP-решение")
    p.add_argument("--obs-type", default="C1", choices=["C1", "P1", "P2"],
                   help="Тип кодового измерения (по умолчанию: C1)")
    p.add_argument("--iono-free", action="store_true",
                   help="Ионосферно-свободная комбинация P1/P2")
    p.add_argument("--hatch", action="store_true",
                   help="Применить фильтр Хатча (сглаживание кода фазой; требует --spp)")
    p.add_argument("--elev-mask", type=float, default=10.0,
                   help="Маска по углу возвышения, градусы (по умолчанию: 10)")

    # Фильтрация
    p.add_argument("--filter", default="moving_average",
                   choices=["moving_average", "median", "savitzky_golay", "savgol", "adaptive"],
                   help="Алгоритм фильтрации (по умолчанию: moving_average)")
    p.add_argument("--window", type=positive_int, default=20,
                   help="Размер окна фильтра, эпох (по умолчанию: 20)")

    # Отбраковка выбросов
    p.add_argument("--reject", default=None,
                   choices=["mahalanobis", "sigma", "iqr"],
                   help="Метод отбраковки выбросов: mahalanobis, sigma, iqr")
    p.add_argument("--reject-threshold", type=float, default=13.8,
                   help="Порог хи-квадрат для Махаланобиса (по умолч.: 13.8 ~ 99.7%% для 3 ст. св.) "
                        "или число сигм для sigma (по умолчанию: 3.0)")
    p.add_argument("--reject-sigma-n", type=float, default=3.0,
                   help="Число сигм для отбраковки sigma (по умолчанию: 3.0)")
    p.add_argument("--reject-iqr-k", type=float, default=1.5,
                   help="Множитель IQR для отбраковки iqr (по умолчанию: 1.5)")

    # Визуализация
    p.add_argument("--no-plot", action="store_true",
                   help="Не строить графики")
    p.add_argument("--no-pdf", action="store_true",
                   help="Не генерировать PDF-отчёт")
    p.add_argument("--no-csv", action="store_true",
                   help="Не экспортировать CSV")
    p.add_argument("--verbose", action="store_true",
                   help="Подробный лог (DEBUG)")

    return p.parse_args()


# ------------------------------------------------------------------
# Получение данных
# ------------------------------------------------------------------

def _obtain_observation_data(
    args: argparse.Namespace, logger: logging.Logger
) -> tuple:
    """
    Получает данные наблюдений одним из трёх путей:
      1. RINEX observation-файл (args.obs_file)
      2. Синтетические данные (args.mock)
      3. Синтетика по умолчанию (500 эпох), если ничего не указано.

    Returns
    -------
    (obs_df, approx_xyz)
    """
    if args.mock > 0:
        logger.info("Генерация %d эпох синтетических данных (seed=%d)", args.mock, args.seed)
        df = generate_mock_data(num_epochs=args.mock, seed=args.seed)
        approx = (df["approx_x"].iloc[0], df["approx_y"].iloc[0], df["approx_z"].iloc[0])
        return df, approx

    if args.obs_file:
        reader = RinexReader(args.obs_file)
        df = reader.read_observation_file()
        approx = reader.approx_position
        return df, approx

    # Ничего не указано — синтетика по умолчанию
    logger.warning(
        "Не указан источник данных (--obs-file или --mock). "
        "Генерируется синтетика по умолчанию: 500 эпох."
    )
    df = generate_mock_data(num_epochs=500, seed=args.seed)
    approx = (df["approx_x"].iloc[0], df["approx_y"].iloc[0], df["approx_z"].iloc[0])
    return df, approx


def _obtain_ephemeris_data(
    args: argparse.Namespace, logger: logging.Logger
) -> tuple:
    """
    Получает эфемериды: NAV-файл и/или SP3.

    Returns
    -------
    (eph_df, sp3_df)
    """
    eph_df = None
    sp3_df = None

    if args.nav_file:
        reader = RinexReader(args.nav_file)
        eph_df = reader.read_nav_file()
        if eph_df.empty:
            logger.warning("NAV-файл не содержит эфемерид: %s", args.nav_file)
        else:
            logger.info("NAV-файл загружен: %d записей", len(eph_df))

    if args.sp3:
        reader = RinexReader(args.sp3)
        sp3_df = reader.read_sp3_file()
        if sp3_df.empty:
            raise InputDataError(
                f"SP3-файл указан явно (--sp3 {args.sp3}), но не прочитан. "
                "Завершение с ошибкой."
            )
        logger.info("SP3-файл загружен: %d записей", len(sp3_df))

    return eph_df, sp3_df


# ------------------------------------------------------------------
# Основной пайплайн
# ------------------------------------------------------------------

def main():
    args = parse_args()

    # Валидация зависимостей аргументов
    if args.hatch and not args.spp:
        raise InputDataError("--hatch требует --spp")

    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level)

    logger.info("=" * 60)
    logger.info("Модуль статической обработки ГНСС-измерений")
    logger.info("=" * 60)

    # 1. Данные
    obs_df, approx_xyz = _obtain_observation_data(args, logger)

    # Определяем референсные координаты для accuracy
    true_xyz = None
    true_coords = [args.true_x, args.true_y, args.true_z]
    if any(v is not None for v in true_coords):
        if not all(v is not None for v in true_coords):
            raise argparse.ArgumentError(
                None,
                "Заданы не все три координаты --true-x, --true-y, --true-z. "
                "Укажите все три значения либо ни одного."
            )
        true_xyz = (args.true_x, args.true_y, args.true_z)
        logger.info("Референсные координаты (CLI): %s", true_xyz)
    elif args.use_approx_as_reference and approx_xyz is not None:
        true_xyz = approx_xyz
        logger.info("Референсные координаты (APPROX POSITION XYZ): %s", true_xyz)

    # 2. SPP (если запрошен)
    spp_df = None
    if args.spp:
        eph_df, sp3_df = _obtain_ephemeris_data(args, logger)

        use_sp3 = sp3_df is not None and not sp3_df.empty
        eph_empty = eph_df is None or eph_df.empty

        if eph_empty and not use_sp3:
            raise NoEphemerisError(
                "Для SPP необходим NAV-файл с эфемеридами (--nav-file) или SP3-файл (--sp3)."
            )

        solver = SppSolver(
            elev_mask=args.elev_mask,
            use_weighted=True,
        )
        # Передаём eph_df (может быть пустым, если SP3) и sp3_df
        spp_df = solver.solve(
            obs_df=obs_df,
            eph_df=eph_df if not eph_empty else None,
            obs_type=args.obs_type,
            iono_free=args.iono_free,
            hatch_smooth=args.hatch,
            sp3_df=sp3_df,
        )

        if spp_df is None or spp_df.empty:
            raise SppConvergenceError(
                "SPP-решение не дало результатов. Проверьте данные."
            )

        spp_notna = spp_df["X"].notna().sum() if "X" in spp_df.columns else 0
        logger.info(
            "SPP: %d эпох, успешных решений: %d",
            len(spp_df), spp_notna,
        )

        df_for_analysis = spp_df
    else:
        # Без SPP — проверяем, есть ли координатные колонки
        if "X" not in obs_df.columns and "X_raw" not in obs_df.columns:
            raise InputDataError(
                "Нет координатных колонок в данных. "
                "Используйте --spp для вычисления координат из RINEX, "
                "либо --mock для синтетики."
            )
        df_for_analysis = obs_df

    # Нормализация имени фильтра: savgol → savitzky_golay
    filter_type = args.filter
    if filter_type == "savgol":
        filter_type = "savitzky_golay"

    # 3. Фильтрация
    analyzer = GnssAnalyzer(
        filter_type=filter_type,
        window_size=args.window,
        outlier_method=args.reject,
        outlier_chi2_threshold=args.reject_threshold,
        outlier_sigma_n=args.reject_sigma_n,
        outlier_iqr_k=args.reject_iqr_k,
        true_xyz=true_xyz,
    )

    result = analyzer.apply_filter(df_for_analysis)
    logger.info(
        "Фильтр %s: precision 3D RMS = %.3f м, снижение разброса = %.1f%%, время = %.4f с",
        result.name, result.precision_rms_3d, result.reduction_pct, result.time_sec,
    )

    # 4. Визуализация
    visualizer = GnssVisualizer(output_dir=args.output_dir)

    image_paths = []
    if not args.no_plot:
        coord_cols = GnssAnalyzer.resolve_columns(df_for_analysis)
        x_col, y_col, z_col = coord_cols[0], coord_cols[1], coord_cols[2]

        # Траектория
        if result.df_filtered is not None and not result.df_filtered.empty:
            image_paths.append(
                visualizer.plot_trajectory_comparison(
                    df_for_analysis, result.df_filtered,
                    x_col=x_col, y_col=y_col,
                )
            )
            image_paths.append(
                visualizer.plot_3d_trajectory(
                    df_for_analysis, result.df_filtered,
                    x_col=x_col, y_col=y_col, z_col=z_col,
                )
            )

        # Временной ряд ошибки (центрированный)
        image_paths.append(
            visualizer.plot_error_time_series(df_for_analysis, col=x_col)
        )

        # Сравнение фильтров
        all_results = analyzer.compare_all_filters(df_for_analysis)
        image_paths.append(
            visualizer.plot_filter_comparison(
                all_results, df_for_analysis,
                x_col=x_col, y_col=y_col, z_col=z_col,
            )
        )

        # DOP (если SPP)
        if spp_df is not None and "gdop" in spp_df.columns:
            image_paths.append(visualizer.plot_dop(spp_df))

        # Skyplot
        if spp_df is not None:
            az_cols = [c for c in spp_df.columns if c.startswith("azimuth_")]
            if az_cols:
                image_paths.append(visualizer.plot_skyplot(spp_df))

        # Статистика
        stats_dict = {
            "sigma_x": result.sigma_x,
            "sigma_y": result.sigma_y,
            "sigma_z": result.sigma_z,
            "precision_rms_3d": result.precision_rms_3d,
            "accuracy_rms_3d": result.accuracy_rms_3d,
            "reduction_pct": result.reduction_pct,
            "time_sec": result.time_sec,
        }
        image_paths.append(visualizer.plot_statistics_bar(stats_dict))

    # 5. Экспорт CSV
    if not args.no_csv:
        output_df = result.df_filtered if result.df_filtered is not None else df_for_analysis
        visualizer.export_csv(output_df)

    # 6. PDF-отчёт
    if not args.no_pdf:
        stats_dict = {
            "sigma_x": result.sigma_x,
            "sigma_y": result.sigma_y,
            "sigma_z": result.sigma_z,
            "precision_rms_3d": result.precision_rms_3d,
            "accuracy_rms_3d": result.accuracy_rms_3d,
            "reduction_pct": result.reduction_pct,
            "time_sec": result.time_sec,
        }
        try:
            pdf_path = visualizer.generate_pdf_report(
                stats=stats_dict,
                image_paths=image_paths,
                report_title="Отчёт обработки ГНСС-данных",
            )
            logger.info("PDF-отчёт создан: %s", pdf_path)
        except Exception as e:
            logger.error("Ошибка создания PDF-отчёта: %s", e)
            if not args.no_pdf:
                raise ReportGenerationError(
                    f"Не удалось создать PDF-отчёт: {e}"
                ) from e

    logger.info("Обработка завершена успешно.")
    logger.info("Результаты сохранены в: %s", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    try:
        main()
    except GnssProcessingError as e:
        logger = logging.getLogger("main")
        logger.error("Критическая ошибка: %s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nПрервано пользователем.", file=sys.stderr)
        sys.exit(130)