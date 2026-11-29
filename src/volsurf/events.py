"""Mega-cap earnings announcements mapped to the trading day on which the market reacts.

An announcement after the close (16:00 or later, or Bloomberg's ``Aft-mkt``) is first traded on the
next trading day; one before the open (before 09:30, or ``Bef-mkt``) on the same day. Announcements
during the session or without a time are left out, since the day of the reaction is ambiguous.
"""

from pathlib import Path

import pandas as pd

from volsurf.dataset import VISIT2

EARNINGS_PATH = VISIT2 / "P2_Earnings.csv"
OPEN, CLOSE = pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=16)


def load_earnings(path: Path = EARNINGS_PATH) -> pd.DataFrame:
    """Announcements as ``ticker``, ``date`` (Timestamp) and ``time`` (str, empty when missing)."""
    raw = pd.read_csv(path, dtype={"time": str}, keep_default_na=False)
    return pd.DataFrame(
        {"ticker": raw["ticker"], "date": pd.to_datetime(raw["date"]), "time": raw["time"].str.strip()}
    )


def session(time: str) -> str | None:
    """``"after"`` (after the close), ``"before"`` (before the open), else None (during or unknown)."""
    if time == "Aft-mkt":
        return "after"
    if time == "Bef-mkt":
        return "before"
    try:
        clock = pd.Timedelta(time)
    except ValueError:
        return None
    if clock >= CLOSE:
        return "after"
    if clock < OPEN:
        return "before"
    return None


def reaction_days(earnings: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Each announcement with a known session and the trading day of ``calendar`` that reacts to it.

    Returns ``ticker``, ``date``, ``session`` and ``reaction``. Announcements whose reaction day falls
    outside ``calendar`` are dropped.
    """
    if not (calendar.is_monotonic_increasing and calendar.is_unique):
        raise ValueError("calendar must be sorted with unique dates")
    out = earnings.assign(session=earnings["time"].map(session)).dropna(subset=["session"])
    after = out["session"].eq("after").to_numpy()
    # first trading day strictly after the date (after the close) or on/after it (before the open)
    position = calendar.searchsorted(out["date"].to_numpy(), side="left")
    position[after] = calendar.searchsorted(out["date"].to_numpy()[after], side="right")
    inside = position < len(calendar)
    out = out[inside].assign(reaction=calendar[position[inside]])
    return out[["ticker", "date", "session", "reaction"]].reset_index(drop=True)


def reaction_counts(earnings: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """Number of announcements reacted to on each day of ``calendar`` (0 on the others)."""
    counts = reaction_days(earnings, calendar)["reaction"].value_counts()
    return counts.reindex(calendar, fill_value=0).rename("reactions")
