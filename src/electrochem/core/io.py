"""CSV, TXT, and XLSX readers with explicit unit conversion and provenance."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .config import TRACE_FIELDS, ImportConfig
from .models import QCFlag, Severity, SourceInfo, TraceData, TraceError, TraceMetadata, UnitConversion

_ALIASES = {
    "potential": {"potential", "e", "ewe", "voltage", "ewe vs eref", "电位", "电压"},
    "current": {"current", "i", "iwe", "<i>", "total current", "电流", "总电流"},
    "current_density": {"current density", "j", "density", "电流密度"},
    "time": {"time", "t", "elapsed time", "时间"},
    "programmed_potential": {"programmed potential", "commanded potential", "set potential", "e set", "设定电位"},
}
_UNITS = {
    "potential": ("V", {"v": 1.0, "mv": 1e-3, "uv": 1e-6}),
    "current": ("A", {"a": 1.0, "ma": 1e-3, "ua": 1e-6, "na": 1e-9, "pa": 1e-12}),
    "current_density": ("mA/cm²", {"a/cm2": 1e3, "ma/cm2": 1.0, "ua/cm2": 1e-3, "na/cm2": 1e-6,
                                   "a/m2": 0.1, "ma/m2": 1e-4}),
    "time": ("s", {"s": 1.0, "sec": 1.0, "ms": 1e-3, "us": 1e-6, "min": 60.0, "h": 3600.0}),
}
_UNITS["programmed_potential"] = _UNITS["potential"]
_TRACE_ARGUMENTS = {
    "potential": "potential_v",
    "current": "current_a",
    "current_density": "current_density_ma_cm2",
    "time": "time_s",
    "programmed_potential": "programmed_potential_v",
}
_DELIMITERS = (",", ";", "\t", "|", "whitespace")
_ANNOTATION = re.compile(r"^(.+?)\s*[\[(]([^\[\]()]+)[\])]\s*$")
_WHITESPACE_HEADER = re.compile(r"\S+(?:[ \t]+(?:\([^()]*\)|\[[^\[\]]*\]))?")


@dataclass(frozen=True, slots=True)
class _Row:
    number: int
    cells: tuple[Any, ...]


def _error(code: str, message: str, *, row: int | None = None, column: str | None = None) -> TraceError:
    return TraceError(QCFlag(code, message, Severity.ERROR, source_row=row, column=column))


def _name(text: str) -> str:
    return " ".join(re.sub(r"[_-]", " ", text.casefold().strip()).split())


def _unit(text: str) -> str:
    text = text.replace("μ", "u").replace("µ", "u")
    text = text.translate(str.maketrans({"²": "2", "⁻": "-", "−": "-", "^": "", "_": "/", "·": " "}))
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"/?(cm|m)-2$", r"/\g<1>2", text)
    # Preserve SI prefix case: mA is milliampere; MA is not.
    return re.sub(r"^([munpM]?)([VA])(?=/|$)", lambda match: match[1] + match[2].lower(), text)


def _recognized_field(text: str) -> str | None:
    return next((field for field, names in _ALIASES.items() if _name(text) in names), None)


def _field_with_unit(field: str | None, unit: str) -> str | None:
    if field == "current" and _unit(unit) in _UNITS["current_density"][1]:
        return "current_density"
    return field


def _describe_header(header: str) -> tuple[str | None, str | None]:
    if match := _ANNOTATION.fullmatch(header):
        unit = match[2].strip()
        field = _field_with_unit(_recognized_field(match[1]), unit)
        label = _name(match[1])
        if label in {"ocp", "open circuit potential"} and _unit(unit) in _UNITS["potential"][1]:
            return "metadata", unit
        if label in {"electrode area", "area"} and _unit(unit) in {"mm2", "cm2"}:
            return "metadata", unit
        resistance_unit = re.fullmatch(r"(?i)(?:k?Ω|k?ohm)", unit)
        if label in {"ru", "solution resistance", "uncompensated resistance"} and resistance_unit:
            return "metadata", unit
        if label == "scan rate" and re.fullmatch(r"(?i)m?\s*v\s*s⁻¹", unit.replace("μ", "u").replace("µ", "u")):
            return "metadata", unit
        if field is not None or any(_unit(unit) in factors for _, factors in _UNITS.values()):
            return field, unit
        return None, None
    field = _recognized_field(header)
    if field is not None:
        return field, None
    # Common labeled acquisition metadata may coexist with potential/current columns.
    if match := re.fullmatch(r"\s*([^\[(]+?)\s*[\[(]([^\[\]()]+)[\])]\s*", header):
        label = _name(match[1])
        unit = match[2].strip()
        if label in {"elapsed time", "time", "t"} and _unit(unit) in _UNITS["time"][1]:
            return "time", unit
        if label in {"ocp", "open circuit potential"} and _unit(unit) in _UNITS["potential"][1]:
            return "metadata", unit
        if label in {"electrode area", "area"} and _unit(unit) in {"mm2", "cm2"}:
            return "metadata", unit
        resistance_unit = re.fullmatch(r"(?i)(?:k?Ω|k?ohm)", unit)
        if label in {"ru", "solution resistance", "uncompensated resistance"} and resistance_unit:
            return "metadata", unit
        if label == "scan rate" and re.fullmatch(r"(?i)m?\s*v\s*s⁻¹", unit.replace("μ", "u").replace("µ", "u")):
            return "metadata", unit
    if _name(header) in {"reference electrode", "ir compensation status", "dataset kind"}:
        return "metadata", None
    # Allow both compact instrument styles such as Ewe/V and API-style headers.
    for index, char in enumerate(header):
        if char == "_" or char == "/" or char.isspace():
            remainder = header[index + 1 :].strip()
            field = _field_with_unit(_recognized_field(header[:index]), remainder)
            if field and _unit(remainder) in _UNITS[field][1]:
                return field, remainder
            if (_name(header[:index]) in {"ocp", "open circuit potential"}
                    and _unit(remainder) in _UNITS["potential"][1]):
                return "metadata", remainder
            if (_name(header[:index]) in {"ru", "solution resistance"}
                    and re.fullmatch(r"(?i)(?:k?Ω|k?ohm)", remainder)):
                return "metadata", remainder
    return None, None


def _is_blank(cells: tuple[Any, ...]) -> bool:
    return all(cell is None or (isinstance(cell, str) and not cell.strip()) for cell in cells)


def _text_rows(content: str, delimiter: str, header_row: int) -> list[_Row]:
    lines = content.splitlines(keepends=True)
    if header_row > len(lines):
        return []
    if delimiter == "whitespace":
        header = _Row(header_row, tuple(_WHITESPACE_HEADER.findall(lines[header_row - 1])))
        return [header, *(
            _Row(number, tuple(line.split())) for number, line in enumerate(lines[header_row:], header_row + 1)
        )]
    reader = csv.reader(lines[header_row - 1 :], delimiter=delimiter, strict=True)
    rows = []
    while True:
        start_line = header_row + reader.line_num
        try:
            cells = next(reader)
        except StopIteration:
            return rows
        except csv.Error as error:
            raise _error("INVALID_DELIMITED_ROW", str(error), row=start_line) from error
        rows.append(_Row(start_line, tuple(cells)))


def _header_score(row: _Row, config: ImportConfig) -> int:
    names = {str(cell).strip() for cell in row.cells}
    recognized = {_describe_header(name)[0] for name in names} - {None}
    recognized.update(field for field, column in config.column_map.items() if column in names)
    return len(recognized)


def _read_text(content: str, config: ImportConfig) -> tuple[list[_Row], str]:
    if config.delimiter is not None:
        return _text_rows(content, config.delimiter, config.header_row), config.delimiter
    stream = io.StringIO(content, newline="")
    for _ in range(config.header_row - 1):
        stream.readline()
    offset = stream.tell()
    first_line = stream.readline()
    if not first_line.strip():
        raise _error("HEADER_MISSING", "The configured header row is empty", row=config.header_row)
    candidates = []
    for delimiter in _DELIMITERS:
        if delimiter == "whitespace":
            cells = tuple(_WHITESPACE_HEADER.findall(first_line))
        else:
            if delimiter not in first_line:
                continue
            stream.seek(offset)
            try:
                cells = tuple(next(csv.reader(stream, delimiter=delimiter, strict=True)))
            except (csv.Error, StopIteration):
                continue
        if len(cells) < 2:
            continue
        score = _header_score(_Row(config.header_row, cells), config)
        candidates.append((score, delimiter))
    best_score = max((score for score, _ in candidates), default=0)
    if best_score < 2:
        raise _error(
            "DELIMITER_UNDETERMINED",
            "Cannot infer two data columns. Specify the delimiter and column mapping.",
            row=config.header_row,
        )
    best = [delimiter for score, delimiter in candidates if score == best_score]
    explicit_delimiters = [delimiter for delimiter in best if delimiter != "whitespace"]
    if len(explicit_delimiters) > 1:
        raise _error("AMBIGUOUS_DELIMITER", f"Possible delimiters: {explicit_delimiters!r}", row=config.header_row)
    delimiter = explicit_delimiters[0] if explicit_delimiters else "whitespace"
    return _text_rows(content, delimiter, config.header_row), delimiter


def _read_workbook(content: bytes, config: ImportConfig) -> tuple[list[_Row], str]:
    try:
        workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            name = config.sheet_name
            worksheets = {sheet.title: sheet for sheet in workbook.worksheets}
            if name is None:
                if len(worksheets) != 1:
                    raise _error("WORKSHEET_REQUIRED", "Specify the worksheet for a multi-sheet workbook")
                name = next(iter(worksheets))
            if name not in worksheets:
                raise _error("WORKSHEET_NOT_FOUND", f"No data worksheet named {name!r}")
            rows = [
                _Row(number, tuple(cells))
                for number, cells in enumerate(
                    worksheets[name].iter_rows(min_row=config.header_row, values_only=True),
                    config.header_row,
                )
            ]
        finally:
            workbook.close()
    except TraceError:
        raise
    except (BadZipFile, InvalidFileException, OSError, KeyError, SyntaxError, ValueError) as error:
        raise _error("INVALID_WORKBOOK", str(error)) from error
    return rows, name


def _resolve_columns(
    headers: tuple[str, ...], config: ImportConfig
) -> dict[str, tuple[int, UnitConversion]]:
    indexes = {}
    descriptions = [_describe_header(header) for header in headers]
    for field in TRACE_FIELDS:
        explicit = config.column_map.get(field)
        if explicit is not None:
            matches = [index for index, header in enumerate(headers) if header == explicit]
            if not matches:
                raise _error("COLUMN_NOT_FOUND", f"Configured column for {field} was not found",
                             row=config.header_row, column=explicit)
        else:
            matches = [index for index, (guess, _) in enumerate(descriptions) if guess == field]
        if not matches:
            continue
        if len(matches) > 1:
            raise _error("AMBIGUOUS_COLUMN", f"Multiple columns match {field}", row=config.header_row)
        index = matches[0]
        header = headers[index]
        if any(index == reserved for reserved, _ in indexes.values()):
            raise _error("COLUMN_REUSED", "A column cannot supply multiple fields", row=config.header_row, column=header)
        header_unit = descriptions[index][1]
        override = config.units.get(field)
        target, factors = _UNITS[field]
        original = override if override is not None else header_unit
        if original is None:
            raise _error("UNIT_REQUIRED", f"Specify the measurement unit for {field}", row=config.header_row, column=header)
        if _unit(original) not in factors:
            raise _error("UNSUPPORTED_UNIT", f"Unsupported unit {original!r} for {field}", row=config.header_row, column=header)
        if header_unit is not None and override is not None and factors.get(_unit(header_unit)) != factors[_unit(override)]:
            raise _error("UNIT_CONFLICT", "The configured unit conflicts with the column header",
                         row=config.header_row, column=header)
        indexes[field] = index, UnitConversion(field, header, original, target, factors[_unit(original)])
    if "potential" not in indexes or not ({"current", "current_density"} & indexes.keys()):
        raise _error("REQUIRED_COLUMNS_MISSING", "Potential and total current or current density are required",
                     row=config.header_row)
    return indexes


def _numeric(value: Any, decimal: str) -> tuple[float, str | None]:
    if value is None or (isinstance(value, str) and value.strip().casefold() in {"", "na", "n/a", "null"}):
        return math.nan, "MISSING_VALUE"
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, str) and decimal == ",":
            if "." in value:
                raise ValueError
            value = value.replace(",", ".")
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan, "INVALID_NUMBER"
    return (parsed, None) if math.isfinite(parsed) else (math.nan, "NONFINITE_NUMBER")


def read_trace(
    path: str | Path,
    import_config: ImportConfig | None = None,
    *,
    metadata: TraceMetadata | None = None,
    synthetic: bool = False,
) -> TraceData:
    """Read a trace and retain original cells, file identity, and source row numbers."""
    config = ImportConfig() if import_config is None else import_config
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".txt", ".xlsx"}:
        raise _error("UNSUPPORTED_FILE", f"Unsupported trace extension {suffix!r}")
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise _error("FILE_READ_FAILED", str(error)) from error
    sheet_name = delimiter = encoding = None
    if suffix == ".xlsx":
        rows, sheet_name = _read_workbook(payload, config)
    else:
        encoding = config.encoding
        try:
            content = payload.decode(encoding)
        except (UnicodeError, LookupError) as error:
            raise _error("TEXT_DECODE_FAILED", str(error)) from error
        rows, delimiter = _read_text(content, config)
    if not rows or _is_blank(rows[0].cells):
        raise _error("HEADER_MISSING", "The configured header row is empty", row=config.header_row)
    headers = tuple("" if cell is None else str(cell).strip() for cell in rows[0].cells)
    columns = _resolve_columns(headers, config)
    numeric = {field: [] for field in columns}
    raw_rows = []
    source_rows = []
    flags = []
    for row in rows[1:]:
        if _is_blank(row.cells):
            continue
        if len(row.cells) != len(headers):
            raise _error("ROW_WIDTH_MISMATCH", f"Expected {len(headers)} columns, found {len(row.cells)}", row=row.number)
        raw_rows.append(row.cells)
        source_rows.append(row.number)
        for field, (index, conversion) in columns.items():
            value, finding = _numeric(row.cells[index], config.decimal_separator)
            converted = value * conversion.factor
            if finding is None and not math.isfinite(converted):
                finding = "NONFINITE_NUMBER"
            if finding:
                flags.append(QCFlag(finding, f"{field} contains no usable numeric sample",
                                    source_row=row.number, column=conversion.source_column))
            numeric[field].append(converted if finding is None else math.nan)
    if not source_rows:
        raise _error("NO_DATA_ROWS", "No measurement rows follow the header", row=config.header_row)
    source = SourceInfo(
        path=str(path.resolve()), sha256=hashlib.sha256(payload).hexdigest(), file_format=suffix[1:],
        sheet_name=sheet_name, delimiter=delimiter, encoding=encoding, headers=headers,
        raw_rows=tuple(raw_rows), conversions=tuple(conversion for _, conversion in columns.values()), synthetic=synthetic,
    )
    return TraceData(
        **{_TRACE_ARGUMENTS[field]: values for field, values in numeric.items()},
        source_rows=source_rows, source=source, metadata=TraceMetadata() if metadata is None else metadata,
        qc_flags=tuple(flags),
    )
