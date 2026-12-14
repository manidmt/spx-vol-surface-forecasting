"""Reader for Bloomberg BDH workbooks saved with cached values (third visit, ``*_VAL.xlsx``).

Layout of a sheet: several bands side by side, separated by two empty columns. In each band, row 1
holds the requested date interval (in the ticker column), row 2 the ticker followed by the field
names, and rows 3 onwards the dates (ticker column) and the values. A band whose first data cell
is a Bloomberg error string (``#N/A ...``) is returned with ``error`` set and no rows. Cells that
are not numbers (empty, ``#N/A N/A``) are read as NaN. The workbooks keep the BDH formulas, so
they are opened with ``data_only=True`` to read the values Excel cached when they were saved.
"""

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

TICKER = re.compile(r".+ (Index|Equity|Comdty|Curncy)$")
SMILE_FIELD = re.compile(r"^(\w+?)_IMPVOL_([\d.]+)%MNY_DF$")


@dataclass
class Band:
    ticker: str
    label: str
    frame: pd.DataFrame  # float64, dates ("date") x fields in sheet order
    error: str | None = None


def _number(value) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return np.nan


def read_bands(path: Path, sheet: str) -> list[Band]:
    """Every band of ``sheet`` in ``path``, left to right.

    Raises ``ValueError`` if a band's dates are not sorted and unique.
    """
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = [tuple(r) for r in wb[sheet].iter_rows(values_only=True)]
    finally:
        wb.close()
    if len(rows) < 3:
        return []
    width = max(len(r) for r in rows)
    rows = [r + (None,) * (width - len(r)) for r in rows]
    header, labels = rows[1], rows[0]
    bands = []
    for j, cell in enumerate(header):
        if not (isinstance(cell, str) and TICKER.match(cell)):
            continue
        fields = []
        k = j + 1
        while k < width and isinstance(header[k], str) and not TICKER.match(header[k]):
            fields.append(header[k])
            k += 1
        label = str(labels[j])
        first = rows[2][j]
        if isinstance(first, str) and first.startswith("#"):
            empty = pd.DataFrame(columns=fields, index=pd.DatetimeIndex([], name="date"), dtype=float)
            bands.append(Band(cell, label, empty, error=first))
            continue
        dates, values = [], []
        for r in rows[2:]:
            if not isinstance(r[j], dt.datetime):
                continue
            dates.append(r[j])
            values.append([_number(v) for v in r[j + 1 : j + 1 + len(fields)]])
        index = pd.DatetimeIndex(dates, name="date")
        if not (index.is_monotonic_increasing and index.is_unique):
            raise ValueError(f"{Path(path).name}/{sheet}/{label}: dates must be sorted with no duplicates")
        frame = pd.DataFrame(
            np.array(values, dtype=float).reshape(len(dates), len(fields)), index=index, columns=fields
        )
        bands.append(Band(cell, label, frame))
    return bands


def grid_point(field: str) -> tuple[str, float]:
    """``"30DAY_IMPVOL_80%MNY_DF"`` -> ``("30DAY", 80.0)``; ``ValueError`` for other fields."""
    match = SMILE_FIELD.match(field)
    if not match:
        raise ValueError(f"{field!r} is not an OVDV implied-volatility field")
    return match.group(1), float(match.group(2))


def to_grid_piece(frame: pd.DataFrame) -> pd.DataFrame:
    """A band's frame with ``(tenor, moneyness)`` columns instead of field names."""
    columns = pd.MultiIndex.from_tuples([grid_point(f) for f in frame.columns], names=["tenor", "moneyness"])
    return pd.DataFrame(frame.to_numpy(dtype=float), index=frame.index, columns=columns)


def merge_pieces(pieces: list[pd.DataFrame]) -> pd.DataFrame:
    """Union of dates and columns of grid pieces; a value given by several pieces must be identical.

    A NaN in one piece is filled by another piece's value. ``ValueError`` if two pieces give
    different finite values for the same date and point (overlapping bands or sources disagree).
    """
    out = pieces[0].copy()
    for piece in pieces[1:]:
        index = out.index.union(piece.index)
        columns = out.columns.union(piece.columns, sort=False)
        a = out.reindex(index=index, columns=columns)
        b = piece.reindex(index=index, columns=columns)
        both = a.notna() & b.notna()
        clash = both & (a != b)
        if clash.to_numpy().any():
            day = clash.index[clash.any(axis=1).to_numpy()][0]
            raise ValueError(
                f"pieces disagree on {int(clash.to_numpy().sum())} values, first on {day.date()}"
            )
        out = a.where(a.notna(), b)
    out.index.name = "date"
    return out
