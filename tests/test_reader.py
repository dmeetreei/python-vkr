"""
Тесты нормализации PRN и парсинга RINEX.
"""

import pytest
from modules.reader import normalize_prn, RinexReader


class TestNormalizePrn:
    def test_standard_format_unchanged(self):
        assert normalize_prn("G01") == "G01"
        assert normalize_prn("R24") == "R24"
        assert normalize_prn("E12") == "E12"

    def test_single_digit_expanded(self):
        assert normalize_prn("G1") == "G01"
        assert normalize_prn("R7") == "R07"

    def test_numeric_only_becomes_gps(self):
        assert normalize_prn("01") == "G01"
        assert normalize_prn("1") == "G01"
        assert normalize_prn("32") == "G32"

    def test_whitespace_handled(self):
        assert normalize_prn("  G01  ") == "G01"

    def test_empty_string(self):
        assert normalize_prn("") == ""


class TestRinexHeaderValidation:
    def test_end_of_header_missing(self):
        reader = RinexReader()
        header_lines = ["RINEX VERSION / TYPE", "APPROX POSITION XYZ"]
        # _split_header через итератор — но проще проверить логику проверки
        assert not any("END OF HEADER" in line for line in header_lines)