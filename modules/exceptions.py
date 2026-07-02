"""
Кастомные исключения программного модуля обработки ГНСС-измерений.

Иерархия построена от общего GnssProcessingError (наследует Exception, не BaseException,
чтобы KeyboardInterrupt и SystemExit проходили мимо наших обработчиков).

Правило использования:
  - Внутри модулей (reader, analyzer, spp, reporter) — только raise.
  - В main.py — единственная точка except GnssProcessingError, преобразующая
    исключение в sys.exit(1).
  - sys.exit() не вызывается нигде, кроме блока if __name__ == "__main__".
"""


class GnssProcessingError(Exception):
    """Базовое исключение модуля обработки ГНСС-данных."""
    pass


class InputDataError(GnssProcessingError):
    """Ошибка, связанная с входными данными (отсутствие, повреждение, неверный формат)."""
    pass


class RinexFormatError(InputDataError):
    """Ошибка формата RINEX-файла (отсутствие маркеров, неверная структура эпох)."""
    pass


class NoDataSourceError(InputDataError):
    """Не указан источник данных (ни RINEX, ни синтетика)."""
    pass


class Sp3ParsingError(InputDataError):
    """Критическая ошибка парсинга SP3-файла (высокая доля битых записей)."""
    pass


class EphemerisError(GnssProcessingError):
    """Ошибка, связанная с эфемеридами (отсутствие, несходимость, экстраполяция)."""
    pass


class NoEphemerisError(EphemerisError):
    """Отсутствуют эфемеридные данные (ни NAV, ни SP3)."""
    pass


class SppConvergenceError(GnssProcessingError):
    """SPP-решатель не сошёлся или не может быть запущен."""
    pass


class ReportGenerationError(GnssProcessingError):
    """Ошибка при генерации отчёта (PDF, графики, CSV)."""
    pass