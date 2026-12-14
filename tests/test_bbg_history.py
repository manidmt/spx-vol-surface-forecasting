import datetime as dt

import pandas as pd

from volsurf.bbg_history import (
    is_history_header,
    option_frame,
    parse_bands,
    parse_history,
    parse_option_ticker,
)

D = dt.datetime


def test_history_header():
    assert is_history_header(("Ticker", "Desde", "Hasta", "Fecha", "PX_BID", "PX_ASK"))
    assert not is_history_header(("20080101 — 20081231", None, None))


def test_parse_history_blocks_and_errors():
    rows = [
        ("SPX US 03/20/15 C2100 Index", "20150102", "20150203", D(2015, 1, 2), 10.0, 11.0, None, "note"),
        (None, None, None, D(2015, 1, 5), 9.5, 10.5),
        (None, None, None, D(2015, 1, 6), "#N/A N/A", None),
        ("SPX US 03/20/15 P2100 Index", "20150102", "20150203", "#N/A Invalid Security"),
        (None, None, None, None, None, None),
        ("SPX US 03/20/15 P2000 Index", "20150102", "20150203", D(2015, 1, 2), 20.0, 21.0),
    ]
    rec, err = parse_history(rows, "book.xlsx", "s1")
    df = pd.DataFrame(
        rec, columns=["book", "sheet", "ticker", "req_from", "req_to", "date", "bid", "ask", "note"]
    )
    assert len(df) == 4
    assert df.loc[2, "bid"] is None or pd.isna(df.loc[2, "bid"])
    assert df.loc[2, "note"] == "#N/A N/A"
    assert df.loc[3, "ticker"] == "SPX US 03/20/15 P2000 Index"
    assert err == [
        ("book.xlsx", "s1", "SPX US 03/20/15 P2100 Index", "20150102", "20150203", "#N/A Invalid Security")
    ]


def test_parse_bands_side_by_side():
    rows = [
        ("2008 band", None, None, "2009 band", None),
        ("USGG3M Index", "PX_LAST", None, "ESH09 Index", "PX_BID"),
        (D(2008, 1, 2), 3.1, None, "#N/A Invalid Security", None),
        (D(2008, 1, 3), 3.2, None, None, None),
        (None, None, None, None, None),
    ]
    rec, err = parse_bands(rows, "b.xlsx", "03_USD")
    assert rec == [
        ("b.xlsx", "03_USD", "USGG3M Index", "2008 band", D(2008, 1, 2), "PX_LAST", 3.1),
        ("b.xlsx", "03_USD", "USGG3M Index", "2008 band", D(2008, 1, 3), "PX_LAST", 3.2),
    ]
    assert err == [("b.xlsx", "03_USD", "ESH09 Index", "2009 band", "#N/A Invalid Security")]


def test_parse_option_ticker():
    assert parse_option_ticker("SPX US 03/20/15 C2100 Index") == (
        "SPX",
        pd.Timestamp("2015-03-20"),
        "C",
        2100.0,
    )
    assert parse_option_ticker("SX5E 06/18/21 P3500 Index") == (
        "SX5E",
        pd.Timestamp("2021-06-18"),
        "P",
        3500.0,
    )
    assert parse_option_ticker("RUT US 01/15/21 C1987.5 Index")[3] == 1987.5
    assert parse_option_ticker("IDG1C 8100 Equity") is None


def test_option_frame_drops_non_options():
    q = pd.DataFrame(
        {"ticker": ["NDX US 03/19/21 C13800 Index", "IDG1C 8100 Equity"], "date": [D(2021, 1, 4)] * 2}
    )
    out = option_frame(q)
    assert out["und"].tolist() == ["NDX"]
    assert out["strike"].tolist() == [13800.0]
