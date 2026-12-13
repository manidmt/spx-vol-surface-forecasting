"""Reader of the visit-3 Bloomberg workbooks (cached values of BDH formulas) into tidy tables.

The workbooks hold two layouts:

* **history** sheets (header ``Ticker | Desde | Hasta | Fecha | PX_BID | PX_ASK``): one block per
  requested contract, the ticker and the requested range on the first row of the block, then one
  row per date with bid and ask;
* **band** sheets: side-by-side BDH blocks, row 1 the band label, row 2 the ticker followed by its
  field names, then dates and values.

``build_tables`` reads every ``*_VAL.xlsx`` under the visit-3 folder (the sealed custody workbook
excluded) and returns ``quotes`` (book, sheet, ticker, req_from, req_to, date, bid, ask, note),
``bands`` (book, sheet, ticker, band, date, field, value) and the Bloomberg error cells of each
layout. Nothing dated on or after ``HOLDOUT_START`` is kept. ``python -m volsurf.bbg_history``
rebuilds the cached parquet copies used by ``load_tables``.
"""

import datetime
import re
from pathlib import Path

import pandas as pd

from volsurf.data import HOLDOUT_START

ROOT = Path(__file__).resolve().parents[2]
VISIT3 = ROOT / "data" / "raw" / "bloomberg" / "visita3_2026-12-13"
CACHE = ROOT / "data" / "interim" / "bbg_history"
SEALED = "custodia"  # sealed hold-out custody folder: never opened
SKIP_SHEETS = ("indice", "ctl", "control")

TICKER = re.compile(r".*(Index|Equity|Comdty|Curncy)$")
OPTION = re.compile(r"^(?P<und>.+?) (?P<exp>\d\d/\d\d/\d\d) (?P<cp>[CP])(?P<k>\d+(?:\.\d+)?) (Index|Equity)$")
QUOTE_COLUMNS = ["book", "sheet", "ticker", "req_from", "req_to", "date", "bid", "ask", "note"]
BAND_COLUMNS = ["book", "sheet", "ticker", "band", "date", "field", "value"]


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_ticker(v) -> bool:
    return isinstance(v, str) and bool(TICKER.match(v))


def is_history_header(row) -> bool:
    """True for the header row of a history sheet (``Ticker`` in A, ``Fecha`` in D)."""
    row = list(row) + [None] * 4
    return row[0] == "Ticker" and row[3] == "Fecha"


def parse_history(rows, book: str, sheet: str) -> tuple[list[tuple], list[tuple]]:
    """Records ``QUOTE_COLUMNS`` and errors ``(book, sheet, ticker, req_from, req_to, error)``.

    ``rows`` are the sheet's rows from the third one on (values only). A row whose column A is a
    ticker opens a block; every row with a datetime in column D adds a quote of the open block.
    Non-numeric bid/ask cells become None and their text is kept in ``note``.
    """
    records, errors, current = [], [], None
    for row in rows:
        a, b, c, d, e, f = (list(row) + [None] * 6)[:6]
        if _is_ticker(a):
            current = (a, None if b is None else str(b), None if c is None else str(c))
            if isinstance(d, str) and d.startswith("#"):
                errors.append((book, sheet, *current, d))
        if current and isinstance(d, datetime.datetime):
            note = e if isinstance(e, str) else (f if isinstance(f, str) else None)
            records.append(
                (book, sheet, *current, d, e if _is_number(e) else None, f if _is_number(f) else None, note)
            )
    return records, errors


def parse_bands(rows, book: str, sheet: str) -> tuple[list[tuple], list[tuple]]:
    """Records ``BAND_COLUMNS`` and errors ``(book, sheet, ticker, band, error)`` of a band sheet."""
    rows = [list(r) for r in rows]
    if len(rows) < 3:
        return [], []
    labels, header = rows[0], rows[1]
    records, errors = [], []
    for j, ticker in enumerate(header):
        if not (_is_ticker(ticker) and j + 1 < len(header)):
            continue
        fields, k = [], j + 1
        while k < len(header) and isinstance(header[k], str) and not _is_ticker(header[k]):
            fields.append(header[k])
            k += 1
        if not fields:
            continue
        band = str(labels[j]) if j < len(labels) else "None"
        first = rows[2][j] if j < len(rows[2]) else None
        if isinstance(first, str) and first.startswith("#"):
            errors.append((book, sheet, ticker, band, first))
            continue
        for r in rows[2:]:
            d = r[j] if j < len(r) else None
            if not isinstance(d, datetime.datetime):
                continue
            for i, field in enumerate(fields):
                v = r[j + 1 + i] if j + 1 + i < len(r) else None
                if _is_number(v):
                    records.append((book, sheet, ticker, band, d, field, float(v)))
    return records, errors


def workbooks(raw_dir: Path = VISIT3) -> list[Path]:
    """The ``*_VAL.xlsx`` workbooks under ``raw_dir``, sealed custody excluded, sorted."""
    return sorted(p for p in Path(raw_dir).rglob("*_VAL.xlsx") if SEALED not in str(p.relative_to(raw_dir)))


def read_workbook(path: Path, book: str) -> tuple[list, list, list, list]:
    """``(quotes, quote_errors, bands, band_errors)`` records of one workbook (cached values)."""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    quotes, quote_errors, bands, band_errors = [], [], [], []
    try:
        for ws in wb.worksheets:
            if ws.title.lower().startswith(SKIP_SHEETS):
                continue
            rows = ws.iter_rows(values_only=True)
            first = next(rows, None)
            if first is None:
                continue
            if is_history_header(first):
                next(rows, None)
                r, e = parse_history(rows, book, ws.title)
                quotes += r
                quote_errors += e
            else:
                r, e = parse_bands([first, *rows], book, ws.title)
                bands += r
                band_errors += e
    finally:
        wb.close()
    return quotes, quote_errors, bands, band_errors


def build_tables(raw_dir: Path = VISIT3, cutoff: pd.Timestamp = HOLDOUT_START) -> dict[str, pd.DataFrame]:
    """Parse every workbook into ``quotes``, ``quote_errors``, ``bands``, ``band_errors``; dates < cutoff."""
    raw_dir = Path(raw_dir)
    q, qe, b, be = [], [], [], []
    for path in workbooks(raw_dir):
        r = read_workbook(path, str(path.relative_to(raw_dir)))
        q += r[0]
        qe += r[1]
        b += r[2]
        be += r[3]
    quotes = pd.DataFrame(q, columns=QUOTE_COLUMNS)
    bands = pd.DataFrame(b, columns=BAND_COLUMNS)
    for df in (quotes, bands):
        df["date"] = pd.to_datetime(df["date"])
    return {
        "quotes": quotes[quotes["date"] < cutoff].reset_index(drop=True),
        "quote_errors": pd.DataFrame(qe, columns=["book", "sheet", "ticker", "req_from", "req_to", "error"]),
        "bands": bands[bands["date"] < cutoff].reset_index(drop=True),
        "band_errors": pd.DataFrame(be, columns=["book", "sheet", "ticker", "band", "error"]),
    }


def save_tables(tables: dict[str, pd.DataFrame], out_dir: Path = CACHE) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet")


def load_tables(cache_dir: Path = CACHE, rebuild: bool = False) -> dict[str, pd.DataFrame]:
    """Cached tables (built from the raw workbooks when missing or ``rebuild``); dates < hold-out."""
    cache_dir = Path(cache_dir)
    names = ("quotes", "quote_errors", "bands", "band_errors")
    if rebuild or not all((cache_dir / f"{n}.parquet").exists() for n in names):
        save_tables(build_tables(), cache_dir)
    tables = {n: pd.read_parquet(cache_dir / f"{n}.parquet") for n in names}
    for n in ("quotes", "bands"):
        tables[n] = tables[n][tables[n]["date"] < HOLDOUT_START]
    return tables


def parse_option_ticker(ticker: str) -> tuple[str, pd.Timestamp, str, float] | None:
    """``(underlying, expiry, 'C'|'P', strike)`` of a Bloomberg option ticker, or None.

    ``SPX US 03/20/15 C2100 Index`` -> ``("SPX", 2015-03-20, "C", 2100.0)``; the ``US`` exchange
    code is dropped so the underlying matches the index name.
    """
    m = OPTION.match(ticker)
    if not m:
        return None
    und = m["und"].removesuffix(" US")
    return und, pd.to_datetime(m["exp"], format="%m/%d/%y"), m["cp"], float(m["k"])


def option_frame(quotes: pd.DataFrame) -> pd.DataFrame:
    """``quotes`` with parsed ``und``, ``expiry``, ``cp``, ``strike`` (non-option tickers dropped)."""
    tickers = pd.Series(quotes["ticker"].unique())
    parsed = tickers.map(parse_option_ticker)
    ok = parsed.notna()
    table = pd.DataFrame(parsed[ok].tolist(), columns=["und", "expiry", "cp", "strike"])
    table["ticker"] = tickers[ok].to_numpy()
    return quotes.merge(table, on="ticker", how="inner")


def main() -> None:
    tables = build_tables()
    save_tables(tables)
    for name, df in tables.items():
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
