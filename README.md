# Программный модуль статической обработки ГНСС-измерений

## Назначение

Инструмент постобработки навигационных данных в формате RINEX. Реализует решение навигационной задачи одноточечного позиционирования (SPP) методом взвешенного МНК через сингулярное разложение (SVD), фильтрацию координатных рядов (4 алгоритма) и отбраковку выбросов (Махаланобис, sigma, IQR).

## Установка

```bash
pip install -r requirements.txt
```

Зависимости: `numpy`, `pandas`, `scipy`, `matplotlib`, `fpdf2`, `numba`.

## Быстрый запуск

```bash
# Синтетика по умолчанию (500 эпох)
python main.py

# Синтетика с заданным числом эпох и фильтром
python main.py --mock 1000 --seed 42 --filter adaptive --window 20

# SPP на реальных RINEX-файлах
python main.py -f data/MRKV_010226.0000_010226.2359_26573.26o \
               -n data/brdc0320.26n --spp --hatch \
               --filter savitzky_golay --window 20 --reject mahalanobis

# Все фильтры с отбраковкой по IQR
python main.py --mock 500 --filter moving_average --reject iqr
```

## Запуск тестов

```bash
pytest tests/ -v
```

## Структура проекта

```
├── main.py                 # Точка входа (CLI, оркестрация)
├── pyproject.toml          # Конфигурация ruff, pytest, coverage
├── requirements.txt        # Зависимости
├── README.md               # Этот файл
├── modules/
│   ├── constants.py        # Физические константы (WGS84, IERS 2010)
│   ├── exceptions.py       # Иерархия кастомных исключений
│   ├── reader.py           # Парсинг RINEX 2/3, NAV, SP3
│   ├── analyzer.py         # Фильтрация + отбраковка выбросов
│   ├── reporter.py         # Визуализация + PDF-отчёт
│   ├── mock_generator.py   # Генератор синтетики
│   └── spp/
│       ├── solver.py       # SPP-оркестратор
│       ├── wls.py          # Взвешенный МНК через SVD
│       ├── ephemeris.py    # Кеплер + SP3-интерполяция
│       ├── hatch.py        # Фильтр Хатча
│       └── sagnac.py       # Коррекция эффекта Саньяка
├── tests/                  # Unit-тесты (pytest)
├── thesis/                 # Расчётно-пояснительная записка
└── data/                   # Входные RINEX/SP3/NAV файлы
```

## Ограничения метода

- SPP по кодовым псевдодальностям; точность ~1–5 м (C/A-код) без ионосферной коррекции.
- Hatch-фильтр требует фазовых измерений (L1/L2).
- SP3-интерполяция — полином Лагранжа 9-го порядка (IGS standard).
- Без APPROX POSITION XYZ SPP-решение невозможно.