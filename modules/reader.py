"""
Модуль чтения RINEX-файлов (Observation и Navigation).
Поддерживает RINEX 2.11 формат наблюдений,
а также NAV-файлы с эфемеридами GPS.

Чтение заголовка выполняется через построчную генерацию.
Тело файла (эпохи) буферизуется для обеспечения произвольного
доступа к строкам измерений. Для очень больших файлов (>100 МБ)
рекомендуется включить режим потоковой обработки (в плане P2).
"""

import io
import logging
import math
import os
import re
import zipfile
from datetime import datetime
from typing import Iterator, Optional

import numpy as np
import pandas as pd

from modules.exceptions import RinexFormatError, InputDataError

logger = logging.getLogger(__name__)


def normalize_prn(raw: str) -> str:
    """
    Единая нормализация PRN для всех парсеров.

    Поддерживаемые форматы:
      "G01" → "G01"
      "G1"  → "G01"
      "01"  → "G01" (числовой, предполагается GPS)
      "1"   → "G01"
      "R24" → "R24"

    Returns
    -------
    str вида "{sys_letter}{two_digit_number}"
    """
    raw = raw.strip()
    if not raw:
        return raw

    # Уже правильный формат: буква + 2 цифры
    if re.match(r'^[GREJCIS]\d{2}$', raw):
        return raw

    # Буква + 1 цифра: G1 → G01
    m = re.match(r'^([GREJCIS])(\d{1})$', raw)
    if m:
        return f"{m.group(1)}0{m.group(2)}"

    # Только цифры: 01 → G01
    m = re.match(r'^(\d{1,2})$', raw)
    if m:
        return f"G{int(m.group(1)):02d}"

    # Неизвестный формат — возвращаем как есть с предупреждением
    logger.warning("normalize_prn: неизвестный формат PRN: %r", raw)
    return raw


class RinexReader:
    """
    Читает RINEX observation-файлы (2.11) и NAV-файлы.

    Для observation-файлов возвращает DataFrame с сырыми измерениями
    (псевдодальности и фазы) и опорной позицией.

    Для NAV-файлов возвращает DataFrame с эфемеридами.
    """

    def __init__(self, filepath: Optional[str] = None):
        self.filepath = filepath
        self._approx_xyz: Optional[tuple[float, float, float]] = None
        self._obs_types: list[str] = []
        self._header_lines: list[str] = []
        self._obs_types_by_sys: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read_observation_file(self) -> pd.DataFrame:
        """
        Читает RINEX observation-файл, парсит эпохи и измерения.

        Returns
        -------
        pd.DataFrame
            Колонки: time, sat_count, approx_x, approx_y, approx_z,
            + колонки измерений: C1_<prn>, L1_<prn>, P2_<prn>, ...

        Raises
        ------
        FileNotFoundError
            Если файл не найден по указанному пути.
        ValueError
            Если путь к файлу не задан, формат не соответствует RINEX 2.11
            или файл не содержит эпох.
        OSError
            При ошибках ввода-вывода (включая проблемы с ZIP-архивами).
        """
        fp = self._resolve_path(self.filepath)
        logger.info("Чтение RINEX observation: %s", fp)

        if not fp:
            raise ValueError(
                f"Путь к файлу не задан (filepath={self.filepath!r})"
            )

        if not os.path.exists(fp):
            raise InputDataError(f"Файл не найден: {fp}")

        line_iter = self._read_lines(fp)

        # Читаем заголовок (до END OF HEADER)
        header_lines, body_iter = self._split_header(line_iter)

        if not any("END OF HEADER" in line for line in header_lines):
            raise RinexFormatError(
                "Не найден маркер 'END OF HEADER' в заголовке RINEX-файла"
            )

        self._approx_xyz = self._parse_approx_position_from_lines(header_lines)
        self._obs_types, self._obs_types_by_sys = self._parse_obs_types_from_lines(header_lines)

        logger.info("Опорная позиция: %s", self._approx_xyz)
        logger.info("Типы наблюдений: %s", self._obs_types)
        if self._obs_types_by_sys:
            logger.info("Типы по системам: %s",
                        {k: v for k, v in self._obs_types_by_sys.items()})

        # Определяем формат (RINEX 2 vs 3)
        version = self._detect_version_from_lines(header_lines)

        if version.startswith("2"):
            epochs = self._parse_epochs_rinex2_stream(body_iter)
        elif version.startswith("3"):
            epochs = self._parse_epochs_rinex3_stream(body_iter)
        else:
            raise ValueError(f"Версия RINEX {version} не поддерживается.")

        if not epochs:
            raise ValueError(
                "Не удалось распарсить ни одной эпохи измерений (epochs=0)."
            )

        df = self._build_observation_dataframe(epochs)
        logger.info("Загружено %d эпох, %d колонок", len(df), len(df.columns))
        return df

    def read_nav_file(self) -> pd.DataFrame:
        """
        Читает RINEX navigation-файл (GPS broadcast ephemeris).

        Returns
        -------
        pd.DataFrame с эфемеридами (одна строка = один спутник на момент TOE).

        Raises
        ------
        FileNotFoundError
            Если NAV-файл не найден.
        """
        fp = self._resolve_path(self.filepath)
        logger.info("Чтение RINEX NAV: %s", fp)

        if not fp or not os.path.exists(fp):
            raise FileNotFoundError(f"NAV-файл не найден: {fp}")

        line_iter = self._read_lines(fp)
        return self._parse_nav_gps_stream(line_iter)

    def read_sp3_file(self) -> pd.DataFrame:
        """
        Читает SP3 файл точных эфемерид (IGS final).

        Returns
        -------
        pd.DataFrame с колонками:
          time, PRN, X, Y, Z, clock (мкс)

        Raises
        ------
        FileNotFoundError
            Если SP3-файл не найден.
        """
        fp = self._resolve_path(self.filepath)
        logger.info("Чтение SP3: %s", fp)

        if not fp or not os.path.exists(fp):
            raise FileNotFoundError(f"SP3-файл не найден: {fp}")

        line_iter = self._read_lines(fp)
        records = []
        current_time = None
        parse_errors = 0
        total_lines = 0

        for line_no, line in enumerate(line_iter, 1):
            line = line.rstrip('\n\r')
            if line.startswith('*'):
                parts = line[1:].strip().split()
                if len(parts) >= 6:
                    try:
                        yy = int(parts[0])
                        mm = int(parts[1])
                        dd = int(parts[2])
                        hh = int(parts[3])
                        mi = int(parts[4])
                        sec = float(parts[5])
                        sec_int = int(sec)
                        usec = int(round((sec - sec_int) * 1_000_000))
                        current_time = datetime(yy, mm, dd, hh, mi, sec_int, usec)
                    except (ValueError, IndexError) as e:
                        logger.warning("SP3: ошибка парсинга заголовка эпохи (строка %d): %s", line_no, e)
            elif line.startswith('P') and current_time is not None and len(line) >= 32:
                total_lines += 1
                prn_raw = line[0:4].strip()
                if prn_raw.startswith('PG'):
                    prn = prn_raw[1:]
                    if len(prn) == 3 and prn[1] == '0':
                        prn = prn[0] + prn[2]
                    try:
                        x = float(line[4:18]) * 1000  # km -> m
                        y = float(line[18:32]) * 1000
                        z = float(line[32:46]) * 1000
                        clk = float(line[46:60]) * 1e-6  # мкс -> с
                        records.append({
                            "time": current_time,
                            "PRN": normalize_prn(prn),
                            "X": x, "Y": y, "Z": z,
                            "clock": clk,
                        })
                    except (ValueError, IndexError) as e:
                        parse_errors += 1
                        logger.warning(
                            "SP3: ошибка парсинга записи спутника (строка %d, PRN=%s): %s",
                            line_no, prn, e,
                        )

        total_entries = max(total_lines, 1)
        if parse_errors > 0:
            error_rate = parse_errors / max(total_entries, 1) * 100
            logger.warning(
                "SP3: ошибок парсинга %d из %d записей (%.1f%%)",
                parse_errors, total_entries, error_rate,
            )
            if total_entries > 0 and error_rate >= 20.0:
                raise RinexFormatError(
                    f"SP3-файл повреждён: доля ошибок парсинга {error_rate:.1f}% ≥ 20%. "
                    f"Ошибок: {parse_errors} из {total_entries} записей."
                )

        logger.info("SP3: %d записей", len(records))
        return pd.DataFrame(records)

    @property
    def approx_position(self) -> Optional[tuple[float, float, float]]:
        """Опорная позиция (ECEF X, Y, Z) из заголовка, если есть."""
        return self._approx_xyz

    @property
    def observation_types(self) -> list[str]:
        """Список типов наблюдений (C1, L1, P2, ...)."""
        return self._obs_types

    # ------------------------------------------------------------------
    # Internals — RINEX version detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_version_from_lines(header_lines: list[str]) -> str:
        for line in header_lines:
            if "RINEX VERSION" in line.upper():
                return line[0:9].strip()
        return "2.11"

    # ------------------------------------------------------------------
    # Internals — path & file I/O
    # ------------------------------------------------------------------

    def _resolve_path(self, filepath: Optional[str]) -> Optional[str]:
        if not filepath:
            return None
        if os.path.isabs(filepath):
            return filepath
        here = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(here, ".."))
        return os.path.join(project_root, filepath)

    def _read_lines(self, fp: str) -> Iterator[str]:
        """
        Чтение строк из файла (включая ZIP-архивы).

        Используется строгая кодировка ASCII (errors="strict").
        Повреждённые байты приведут к исключению UnicodeDecodeError.
        """
        if fp.lower().endswith(".zip"):
            with zipfile.ZipFile(fp, "r") as z:
                names = z.namelist()
                rnx = [n for n in names if re.search(
                    r"\.(\d\do|o|rnx)$", n, re.IGNORECASE
                )]
                target = rnx[0] if rnx else names[0]
                with z.open(target) as f:
                    wrapped = io.TextIOWrapper(f, encoding="ascii", errors="strict")
                    yield from wrapped
        else:
            with open(fp, "rb") as f:
                for line_bytes in f:
                    yield line_bytes.decode("ascii", errors="strict")

    def _split_header(
        self, line_iter: Iterator[str]
    ) -> tuple[list[str], Iterator[str]]:
        """
        Читает заголовок RINEX (до END OF HEADER включительно)
        и возвращает (строки заголовка, итератор остатка файла).
        """
        header_lines = []
        for line in line_iter:
            header_lines.append(line)
            if "END OF HEADER" in line:
                break
        return header_lines, line_iter

    # ------------------------------------------------------------------
    # Internals — header parsing (из списка строк заголовка)
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_approx_position_from_lines(
        header_lines: list[str]
    ) -> Optional[tuple[float, float, float]]:
        for line in header_lines:
            if "APPROX POSITION XYZ" in line:
                try:
                    return (
                        float(line[0:14]),
                        float(line[14:28]),
                        float(line[28:42]),
                    )
                except (ValueError, IndexError):
                    logger.warning(
                        "Не удалось разобрать APPROX POSITION XYZ "
                        "из строки: %s", line.strip(),
                    )
                    return None
            if "END OF HEADER" in line:
                break
        return None

    @staticmethod
    def _parse_obs_types_from_lines(
        header_lines: list[str]
    ) -> tuple[list[str], dict[str, list[str]]]:
        """
        Извлекает типы наблюдений из заголовка (RINEX 2 и 3).

        Returns
        -------
        (obs_types, obs_types_by_sys) — плоский список и словарь по системам.
        """
        types: list[str] = []
        by_sys: dict[str, list[str]] = {}

        i = 0
        while i < len(header_lines):
            line = header_lines[i]
            if "END OF HEADER" in line:
                break

            if "# / TYPES OF OBSERV" in line:
                try:
                    n = int(line[0:6])
                except ValueError:
                    i += 1
                    continue
                body = line[6:60]
                types.extend(body.split())

                # RINEX 2: если n > количество типов в первой строке,
                # остальные на следующих строках (CONTINUED)
                already = len(body.split())
                while already < n:
                    i += 1
                    if i >= len(header_lines):
                        break
                    cont_line = header_lines[i]
                    cont_body = cont_line[6:60]
                    types.extend(cont_body.split())
                    already += len(cont_body.split())
                i += 1
                continue

            if "SYS / # / OBS TYPES" in line:
                sys_id = line[0:1].strip()
                try:
                    n = int(line[4:6])
                except ValueError:
                    n = 0
                body = line[7:60]
                extracted = body.split()
                cur_types = extracted[:n] if n else extracted
                types.extend(cur_types)
                by_sys.setdefault(sys_id, []).extend(cur_types)

                # Продолжения (если есть)
                already = len(extracted[:n]) if n else len(extracted)
                while n and already < n:
                    i += 1
                    if i >= len(header_lines):
                        break
                    cont_line = header_lines[i]
                    if "SYS / # / OBS TYPES" in cont_line:
                        i -= 1  # следующая система
                        break
                    cont_body = cont_line[7:60]
                    cont_extracted = cont_body.split()
                    take = min(len(cont_extracted), n - already)
                    cur_types.extend(cont_extracted[:take])
                    types.extend(cont_extracted[:take])
                    by_sys[sys_id].extend(cont_extracted[:take])
                    already += take
                i += 1
                continue

            i += 1

        return types, by_sys

    # ------------------------------------------------------------------
    # Internals — epoch + observation parsing (RINEX 2)
    # ------------------------------------------------------------------

    def _parse_epochs_rinex2_stream(
        self, line_iter: Iterator[str]
    ) -> list[dict]:
        """
        Парсер строк эпох RINEX 2.11.

        Буферизует тело файла в список для произвольного доступа
        к строкам измерений. Для файлов >100 МБ — ограничение по памяти.
        В плане P2: переход на кольцевой буфер.
        """
        epochs = []
        parse_errors = 0

        lines_list = list(line_iter)
        n_lines = len(lines_list)
        i = 0

        while i < n_lines:
            line = lines_list[i]

            # Пропускаем строки-продолжения списка спутников
            # (начинаются с пробела и содержат PRN типа G01, R24, ...)
            if len(line) >= 3 and line[0] == ' ' and len(line.strip()) > 0:
                stripped = line.strip()
                if any(stripped.startswith(p) for p in ('G', 'R', 'E', 'C', 'J', 'I', 'S')):
                    i += 1
                    continue

            if len(line) < 32:
                i += 1
                continue

            try:
                yy = int(line[1:3].strip())
                mm = int(line[4:6].strip())
                dd = int(line[7:9].strip())
                hh = int(line[10:12].strip())
                mi = int(line[13:15].strip())
                ss = float(line[15:26].strip())
                flag = int(line[28:29].strip() or "0")
                nsat = int(line[29:32].strip() or "0")

                if flag in (0, 1) and nsat > 0:
                    year = 2000 + yy if yy < 80 else 1900 + yy
                    sec_int = int(ss)
                    usec = int(round((ss - sec_int) * 1_000_000))
                    t = datetime(year, mm, dd, hh, mi, sec_int, usec)

                    # Парсим список спутников (с учётом строк продолжения)
                    sat_text = line[32:] if len(line) > 32 else ""
                    continuation_idx = i + 1
                    while continuation_idx < n_lines and nsat > 12:
                        cont_line = lines_list[continuation_idx]
                        if len(cont_line) >= 3 and cont_line[0] == ' ' and len(cont_line.strip()) > 0:
                            stripped = cont_line.strip()
                            if any(stripped.startswith(p) for p in ('G', 'R', 'E', 'C', 'J', 'I', 'S')):
                                sat_text += cont_line[32:] if len(cont_line) > 32 else cont_line
                                continuation_idx += 1
                                continue
                        break

                    sat_list = self._parse_sat_list_rinex2(sat_text, nsat)

                    # Нормализуем PRN
                    sat_list = [normalize_prn(s) for s in sat_list]

                    # Вычисляем количество строк с измерениями (по спутникам)
                    n_obs_types = len(self._obs_types) if self._obs_types else 6
                    lines_per_sat = int(math.ceil(n_obs_types / 5))
                    lines_per_epoch = nsat * lines_per_sat

                    obs_start = continuation_idx
                    obs_end = min(obs_start + lines_per_epoch, n_lines)
                    obs_lines = lines_list[obs_start:obs_end]

                    epochs.append({
                        "time": t,
                        "flag": flag,
                        "nsat": nsat,
                        "sat_list": sat_list,
                        "obs_lines": obs_lines,
                    })

                    i = obs_end
                    continue

            except (ValueError, IndexError) as e:
                parse_errors += 1
                logger.warning(
                    "Ошибка парсинга строки эпохи (строка %d): %s", i + 1, e
                )

            i += 1

        total_processed = len(epochs) + parse_errors
        if total_processed > 0 and (
            len(epochs) == 0 or parse_errors / total_processed > 0.10
        ):
            raise RinexFormatError(
                f"Повреждённый RINEX-файл: ошибок парсинга {parse_errors} "
                f"из {total_processed} записей "
                f"({parse_errors / total_processed * 100:.1f}%). "
                f"Успешно разобрано эпох: {len(epochs)}."
            )

        return epochs

    @staticmethod
    def _parse_sat_list_rinex2(text: str, nsat: int) -> list[str]:
        """
        Парсит список спутников из строки эпохи RINEX 2 (и строк продолжения).
        Формат: A1 + I2 (система + номер), записи идут без разделителей.
        Пример: 'R24R 7G27R 1R10G23G 2R23R 8R22G24G32'
        """
        matches = re.findall(r'[GREJCIS]\s?\d{1,2}', text)
        result = [m.replace(' ', '') for m in matches]
        return result[:nsat]

    # ------------------------------------------------------------------
    # Internals — epoch parsing (RINEX 3)
    # ------------------------------------------------------------------

    def _parse_epochs_rinex3_stream(
        self, line_iter: Iterator[str]
    ) -> list[dict]:
        """
        Парсер строк эпох RINEX 3.

        Буферизует тело файла в список. Для файлов >100 МБ —
        ограничение по памяти (в плане P2: кольцевой буфер).
        """
        lines_list = list(line_iter)
        n_lines = len(lines_list)

        obs_types_by_sys = self._obs_types_by_sys
        if not obs_types_by_sys:
            logger.warning("RINEX 3: SYS / # / OBS TYPES не найдены")
            return []

        epochs = []
        i = 0

        while i < n_lines:
            line = lines_list[i]
            if not line.startswith('>'):
                i += 1
                continue

            try:
                parts = line[1:].split()
                if len(parts) < 8:
                    i += 1
                    continue
                year = int(parts[0])
                month = int(parts[1])
                day = int(parts[2])
                hour = int(parts[3])
                minute = int(parts[4])
                sec = float(parts[5])
                flag = int(parts[6])
                nsat = int(parts[7])

                sec_int = int(sec)
                usec = int(round((sec - sec_int) * 1_000_000))
                t = datetime(year, month, day, hour, minute, sec_int, usec)

                sat_list = []
                obs_lines = []
                for s in range(nsat):
                    if i + 1 + s >= n_lines:
                        break
                    obs_line = lines_list[i + 1 + s]
                    raw_sat = obs_line[:3].strip()
                    sat_code = normalize_prn(raw_sat.replace(' ', ''))
                    sat_list.append(sat_code)
                    obs_lines.append(obs_line)

                epochs.append({
                    "time": t,
                    "flag": flag,
                    "nsat": nsat,
                    "sat_list": sat_list,
                    "obs_lines": obs_lines,
                    "is_rinex3": True,
                })

                i += 1 + nsat
            except (ValueError, IndexError) as e:
                logger.warning(
                    "Ошибка парсинга строки эпохи RINEX 3 (строка %d): %s",
                    i + 1, e,
                )
                i += 1

        self._obs_types_by_sys = obs_types_by_sys
        return epochs

    def _build_observation_dataframe(
        self,
        epochs: list[dict],
    ) -> pd.DataFrame:
        """
        Строит DataFrame с измерениями.

        Для каждой эпохи извлекает значения псевдодальностей и фаз
        для каждого спутника согласно типам наблюдений.
        """
        n_obs_types = len(self._obs_types) if self._obs_types else 6
        records = []

        _R3_TO_R2 = {
            "C1C": "C1", "C1W": "C1", "C1X": "C1", "C1L": "C1",
            "C2W": "C2", "C2X": "C2", "C2L": "C2", "C2S": "C2",
            "C5X": "C5", "C5Q": "C5",
            "P1":  "P1", "P2":  "P2",
            "L1C": "L1", "L1W": "L1", "L1X": "L1",
            "L2W": "L2", "L2X": "L2", "L2S": "L2", "L2L": "L2",
            "L5X": "L5", "L5Q": "L5",
            "D1C": "D1", "D2W": "D2",
            "S1C": "S1", "S2W": "S2",
        }

        for ep in epochs:
            rec = {
                "time": ep["time"],
                "sat_count": ep["nsat"],
            }
            if self._approx_xyz:
                rec["approx_x"] = self._approx_xyz[0]
                rec["approx_y"] = self._approx_xyz[1]
                rec["approx_z"] = self._approx_xyz[2]

            is_rinex3 = ep.get("is_rinex3", False)
            obs_lines = ep["obs_lines"]
            sat_list = ep["sat_list"]

            if is_rinex3:
                for idx, sat_code in enumerate(sat_list):
                    if idx >= len(obs_lines):
                        continue
                    parts = obs_lines[idx].split()
                    if len(parts) < 2:
                        continue
                    sys_id = sat_code[0] if sat_code else 'G'
                    obs_types = self._obs_types_by_sys.get(sys_id, [])
                    for j, ot in enumerate(obs_types):
                        r2code = _R3_TO_R2.get(ot, ot)
                        col_name_r3 = f"{ot}_{sat_code}"
                        col_name_r2 = f"{r2code}_{sat_code}"
                        if j + 1 < len(parts):
                            try:
                                val = float(parts[j + 1])
                                rec[col_name_r3] = val
                                rec[col_name_r2] = val
                            except ValueError as e:
                                logger.debug(
                                    "Нечисловое значение в RINEX 3 "
                                    "(sat=%s, ot=%s): %s",
                                    sat_code, ot, e,
                                )
            else:
                # RINEX 2: парсим строки измерений (16-символьные поля)
                all_values = []
                for obs_line in obs_lines:
                    line_vals = self._parse_observation_line_80(obs_line)
                    all_values.extend(line_vals)

                obs_per_sat = n_obs_types
                for sat_idx, sat_prn in enumerate(sat_list):
                    start = sat_idx * obs_per_sat
                    end = start + obs_per_sat
                    sat_vals = (
                        all_values[start:end]
                        if start < len(all_values)
                        else []
                    )

                    for type_idx, obs_type in enumerate(self._obs_types):
                        col_name = f"{obs_type}_{sat_prn}"
                        if (
                            type_idx < len(sat_vals)
                            and sat_vals[type_idx] is not None
                        ):
                            rec[col_name] = sat_vals[type_idx]

            records.append(rec)

        df = pd.DataFrame(records)
        return df

    # ------------------------------------------------------------------
    # Парсинг строки измерений RINEX 2: 16-символьные поля
    # ------------------------------------------------------------------

    _RE_NUMERIC_CLEAN = re.compile(r'[^0-9.+\-]')

    @staticmethod
    def _parse_observation_line_80(line: str) -> list[Optional[float]]:
        """
        Парсит одну 80-символьную строку измерений RINEX 2.

        Каждое наблюдение занимает 16 символов:
          [0:14] — значение (F14.3)
          [14:15] — LLI (Loss of Lock Indicator)
          [15:16] — SSI (Signal Strength Indicator)

        Строка содержит до 5 наблюдений (80 / 16 = 5).
        """
        values: list[Optional[float]] = []
        for block_start in range(0, 80, 16):
            if block_start + 14 > len(line):
                break
            field = line[block_start:block_start + 14]

            stripped = field.strip()
            if not stripped:
                values.append(None)
                continue

            cleaned = RinexReader._RE_NUMERIC_CLEAN.sub('', stripped)
            if not cleaned or cleaned == '.':
                values.append(None)
            else:
                try:
                    values.append(float(cleaned))
                except ValueError:
                    values.append(None)
        return values

    # ------------------------------------------------------------------
    # Internals — NAV parsing
    # ------------------------------------------------------------------

    def _parse_nav_gps_stream(self, line_iter: Iterator[str]) -> pd.DataFrame:
        """
        Парсит RINEX NAV файл (GPS broadcast ephemeris) из итератора строк.

        Returns
        -------
        pd.DataFrame с колонками:
          PRN, toc, af0, af1, af2, IODE, Crs, delta_n, M0,
          Cuc, e, Cus, sqrt_A, toe_sec, Cic, OMEGA0, Cis,
          i0, Crc, omega, OMEGADOT, iDOT, week, ...
        """
        lines = list(line_iter)  # NAV-файлы малы (~сотни КБ), допустимо

        records = []
        i = 0
        while i < len(lines) and "END OF HEADER" not in lines[i]:
            i += 1
        i += 1

        # Автоопределение формата
        nav_fmt = self._detect_nav_format_from_lines(lines)

        while i + 7 < len(lines):
            prn = "?"
            try:
                line0 = lines[i]
                if len(line0) < 40:
                    i += 1
                    continue

                prn_str = line0[0:3].strip()

                # Поддержка числовых PRN в RINEX 2 NAV: 01 → G01
                if prn_str.isdigit():
                    prn = normalize_prn(prn_str)
                elif prn_str.startswith(("G", "R", "E", "C", "J", "I", "S")):
                    prn = normalize_prn(prn_str)
                else:
                    i += 8
                    continue

                if nav_fmt == 3:
                    year = int(line0[4:8])
                    mm = int(line0[9:11])
                    dd = int(line0[12:14])
                    hh = int(line0[15:17])
                    mi = int(line0[18:20])
                    sec_int = int(line0[20:22])
                    af0 = float(line0[23:42].replace('D', 'E'))
                    af1 = float(line0[42:61].replace('D', 'E'))
                    af2 = float(line0[61:80].replace('D', 'E'))
                else:
                    yy = int(line0[4:6])
                    mm = int(line0[7:9])
                    dd = int(line0[10:12])
                    hh = int(line0[13:15])
                    mi = int(line0[16:18])
                    ss = float(line0[19:22])
                    af0 = float(line0[23:42].replace('D', 'E'))
                    af1 = float(line0[42:61].replace('D', 'E'))
                    af2 = float(line0[61:80].replace('D', 'E'))
                    year = 2000 + yy if yy < 80 else 1900 + yy
                    sec_int = int(ss)

                toc = datetime(year, mm, dd, hh, mi, sec_int)

                def _f(s):
                    return float(s.replace('D', 'E'))

                l1 = lines[i + 1]
                IODE = _f(l1[4:23])
                Crs = _f(l1[23:42])
                delta_n = _f(l1[42:61])
                M0 = _f(l1[61:80])

                l2 = lines[i + 2]
                Cuc = _f(l2[4:23])
                e = _f(l2[23:42])
                Cus = _f(l2[42:61])
                sqrt_A = _f(l2[61:80])

                l3 = lines[i + 3]
                toe_sec = _f(l3[4:23])
                Cic = _f(l3[23:42])
                OMEGA0 = _f(l3[42:61])
                Cis = _f(l3[61:80])

                l4 = lines[i + 4]
                i0 = _f(l4[4:23])
                Crc = _f(l4[23:42])
                omega = _f(l4[42:61])
                OMEGADOT = _f(l4[61:80])

                l5 = lines[i + 5]
                iDOT = _f(l5[4:23])
                week = _f(l5[42:61]) if l5[42:61].strip() else None

                l6 = lines[i + 6]
                TGD = _f(l6[42:61])

                records.append({
                    "PRN": prn,
                    "toc": toc,
                    "af0": af0,
                    "af1": af1,
                    "af2": af2,
                    "IODE": IODE,
                    "Crs": Crs,
                    "delta_n": delta_n,
                    "M0": M0,
                    "Cuc": Cuc,
                    "e": e,
                    "Cus": Cus,
                    "sqrt_A": sqrt_A,
                    "toe_sec": toe_sec,
                    "Cic": Cic,
                    "OMEGA0": OMEGA0,
                    "Cis": Cis,
                    "i0": i0,
                    "Crc": Crc,
                    "omega": omega,
                    "OMEGADOT": OMEGADOT,
                    "iDOT": iDOT,
                    "week": week,
                    "TGD": TGD,
                })

                i += 8

            except (ValueError, IndexError) as e:
                logger.warning(
                    "Ошибка парсинга блока эфемерид (строка %d, PRN=%s): %s. "
                    "Пропускаю 8 строк — поиск следующей записи.",
                    i + 1, prn, e,
                )
                i += 8
                continue

        logger.info("Распаршено %d записей эфемерид", len(records))
        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # NAV format detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_nav_format_from_lines(lines: list[str]) -> int:
        """
        Определяет формат NAV-файла: 2 (RINEX 2) или 3 (RINEX 3).
        """
        for i, line in enumerate(lines):
            if "END OF HEADER" in line:
                for j in range(i + 1, min(i + 200, len(lines))):
                    candidate = lines[j]
                    if len(candidate) < 23:
                        continue
                    prn = candidate[0:3].strip()
                    # Поддержка числовых PRN
                    if prn.isdigit() or prn.startswith(("G", "R", "E", "C", "J", "I", "S")):
                        year_part = candidate[4:8].strip()
                        try:
                            if len(year_part) == 4 and int(year_part) > 1980:
                                return 3
                        except ValueError:
                            pass
                        return 2
                break
        return 2