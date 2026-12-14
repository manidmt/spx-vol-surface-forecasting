import datetime as dt

import numpy as np
import openpyxl
import pandas as pd
import pytest

from volsurf.bdh import grid_point, merge_pieces, read_bands, to_grid_piece

FIELDS = ["30DAY_IMPVOL_80%MNY_DF", "30DAY_IMPVOL_90.0%MNY_DF", "60DAY_IMPVOL_120%MNY_DF"]


def _write_book(path, bands, sheet="S") -> None:
    """``bands``: list of (label, ticker, fields, rows), rows = [(date, v1, v2, ...)] or [error string]."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    col = 1
    for label, ticker, fields, rows in bands:
        ws.cell(1, col, label)
        ws.cell(2, col, ticker)
        for k, field in enumerate(fields):
            ws.cell(2, col + 1 + k, field)
        for i, row in enumerate(rows):
            for k, value in enumerate(row):
                if value is not None:
                    ws.cell(3 + i, col + k, value)
        col += 1 + len(fields) + 2  # two empty columns between bands
    wb.save(path)


def test_read_bands_side_by_side(tmp_path):
    path = tmp_path / "book.xlsx"
    _write_book(
        path,
        [
            (
                "20190102 — 20190104",
                "SX5E Index",
                FIELDS,
                [
                    (dt.datetime(2019, 1, 2), 30.0, 25.0, 18.0),
                    (dt.datetime(2019, 1, 3), 31.0, None, "#N/A N/A"),
                    (dt.datetime(2019, 1, 4), 32.0, 26.0, 19.0),
                ],
            ),
            ("20180101 — 20181231", "SX5E Index", FIELDS, [(dt.datetime(2018, 12, 31), 29.0, 24.0, 17.0)]),
        ],
    )
    bands = read_bands(path, "S")
    assert [b.label for b in bands] == ["20190102 — 20190104", "20180101 — 20181231"]
    assert all(b.ticker == "SX5E Index" and b.error is None for b in bands)
    first = bands[0].frame
    assert list(first.columns) == FIELDS
    assert list(first.index) == list(pd.to_datetime(["2019-01-02", "2019-01-03", "2019-01-04"]))
    assert first.index.name == "date"
    assert first.dtypes.unique().tolist() == [np.dtype(float)]
    assert np.isnan(first.loc["2019-01-03", FIELDS[1]]) and np.isnan(first.loc["2019-01-03", FIELDS[2]])
    assert len(bands[1].frame) == 1  # rows past the end of a shorter band are not read


def test_read_bands_flags_error_band(tmp_path):
    path = tmp_path / "book.xlsx"
    _write_book(path, [("20210101 — 20211231", "DAX Index", FIELDS, [("#N/A Requesting Data...",)])])
    (band,) = read_bands(path, "S")
    assert band.error == "#N/A Requesting Data..."
    assert band.frame.empty


def test_read_bands_rejects_unsorted_dates(tmp_path):
    path = tmp_path / "book.xlsx"
    rows = [(dt.datetime(2019, 1, 3), 1.0, 1.0, 1.0), (dt.datetime(2019, 1, 2), 1.0, 1.0, 1.0)]
    _write_book(path, [("x", "DAX Index", FIELDS, rows)])
    with pytest.raises(ValueError, match="sorted"):
        read_bands(path, "S")


def test_grid_point():
    assert grid_point("30DAY_IMPVOL_80%MNY_DF") == ("30DAY", 80.0)
    assert grid_point("12MTH_IMPVOL_97.5%MNY_DF") == ("12MTH", 97.5)
    with pytest.raises(ValueError):
        grid_point("PX_LAST")


def test_to_grid_piece_and_merge(tmp_path):
    days = pd.DatetimeIndex(pd.to_datetime(["2019-01-02", "2019-01-03"]), name="date")
    a = pd.DataFrame([[1.0, 2.0], [3.0, np.nan]], index=days, columns=FIELDS[:2])
    b = pd.DataFrame([[5.0], [6.0]], index=days, columns=FIELDS[2:])
    later = pd.DataFrame(
        [[4.0, 4.5]], index=pd.DatetimeIndex([pd.Timestamp("2019-01-04")], name="date"), columns=FIELDS[:2]
    )
    out = merge_pieces([to_grid_piece(a), to_grid_piece(b), to_grid_piece(later)])
    assert list(out.columns) == [("30DAY", 80.0), ("30DAY", 90.0), ("60DAY", 120.0)]
    assert out.columns.names == ["tenor", "moneyness"]
    assert len(out) == 3 and np.isnan(out.loc["2019-01-04", ("60DAY", 120.0)])
    assert out.loc["2019-01-03", ("60DAY", 120.0)] == 6.0


def test_merge_pieces_fills_gaps_but_rejects_conflicts():
    days = pd.DatetimeIndex(pd.to_datetime(["2019-01-02"]), name="date")
    cols = pd.MultiIndex.from_tuples([("30DAY", 80.0)], names=["tenor", "moneyness"])
    one = pd.DataFrame([[1.0]], index=days, columns=cols)
    same, gap = one.copy(), pd.DataFrame([[np.nan]], index=days, columns=cols)
    assert merge_pieces([one, same, gap]).iloc[0, 0] == 1.0
    with pytest.raises(ValueError, match="disagree"):
        merge_pieces([one, one + 0.1])
