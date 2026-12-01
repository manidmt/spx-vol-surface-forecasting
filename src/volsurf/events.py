"""Mega-cap earnings announcements mapped to the trading day on which the market reacts.

An announcement at or after the effective NYSE close (16:00 ET normally, 13:00 ET on scheduled
early-close trading days, or Bloomberg's ``Aft-mkt``) is first traded on the next trading day; one
before the open (before 09:30 ET, or ``Bef-mkt``) on the same day. Announcements during the session
or without a time are left out, since the day of the reaction is ambiguous.
"""

from pathlib import Path

import pandas as pd

from volsurf.dataset import VISIT2

EARNINGS_PATH = VISIT2 / "P2_Earnings.csv"
OPEN = pd.Timedelta(hours=9, minutes=30)
CLOSE = pd.Timedelta(hours=16)
EARLY_CLOSE = pd.Timedelta(hours=13)

# Scheduled NYSE / ICE equity early closes at 13:00 ET
# (source: NYSE / ICE Holidays & Trading Hours, https://www.nyse.com/markets/hours-calendars):
# - July 3 (day before Independence Day) when it is a trading day (Mon-Thu; Friday July 3 is the
#   observed Independence Day full closure when July 4 falls on Saturday).
# - Day after Thanksgiving (Black Friday: the Friday after the 4th Thursday of November).
# - December 24 (Christmas Eve) when it is a trading day (Mon-Thu; Friday Dec 24 is the observed
#   Christmas full closure when Dec 25 falls on Saturday).
# Historical exceptions captured for completeness:
# - Pre-2013 Thursday Independence Day (e.g. 1996, 2002): NYSE closed early at 13:00 ET on Friday
#   July 5 rather than Wednesday July 3; from 2013 onward (2013, 2019, 2024, ...) Wednesday July 3
#   is the early close. (No Thursday July 4 occurred in 2005-2012.)
# - 1997 Christmas week: NYSE closed early on Friday 1997-12-26 instead of Wednesday 1997-12-24.
# - 1999-12-31 (Y2K): ad-hoc 13:00 ET early close.
_ADHOC_EARLY_CLOSES = frozenset({pd.Timestamp("1997-12-26"), pd.Timestamp("1999-12-31")})
_ADHOC_REGULAR_CLOSES = frozenset({pd.Timestamp("1997-12-24")})


def load_earnings(path: Path = EARNINGS_PATH) -> pd.DataFrame:
    """Announcements as ``ticker``, ``date`` (Timestamp) and ``time`` (str, empty when missing)."""
    raw = pd.read_csv(path, dtype={"time": str}, keep_default_na=False)
    return pd.DataFrame(
        {"ticker": raw["ticker"], "date": pd.to_datetime(raw["date"]), "time": raw["time"].str.strip()}
    )


def is_early_close(
    date: pd.Timestamp | str,
    calendar: pd.DatetimeIndex | None = None,
) -> bool:
    """True if ``date`` is a scheduled NYSE 13:00 ET early-close trading day.

    When ``calendar`` is supplied, ``date`` must also appear in ``calendar`` (preventing observed
    holidays or unscheduled full closures from being treated as half-day sessions).
    """
    day = pd.Timestamp(date).normalize()
    if pd.isna(day):
        return False
    if calendar is not None:
        cal = calendar if calendar.is_normalized else calendar.normalize()
        if day not in cal:
            return False
    if day in _ADHOC_REGULAR_CLOSES:
        return False
    if day in _ADHOC_EARLY_CLOSES:
        return True
    weekday = day.weekday()
    if weekday >= 5:
        return False
    # Day after Thanksgiving: Friday after the 4th Thursday of November (Nov 22-28 -> Fri Nov 23-29)
    if day.month == 11 and weekday == 4 and 23 <= day.day <= 29:
        return True
    # Independence Day early close: Mon-Thu Jul 3 (pre-2013 Thu Jul 4 used Fri Jul 5 instead of Wed Jul 3)
    if day.month == 7:
        if day.year >= 2013:
            return day.day == 3 and weekday < 4
        return (day.day == 3 and weekday in (0, 1, 3)) or (day.day == 5 and weekday == 4)
    # Christmas Eve early close: Mon-Thu Dec 24 (Fri Dec 24 is observed Christmas full closure)
    if day.month == 12 and day.day == 24 and weekday < 4:
        return True
    return False


def market_close(
    date: pd.Timestamp | str | None = None,
    calendar: pd.DatetimeIndex | None = None,
) -> pd.Timedelta:
    """Effective NYSE equity close time (13:00 ET on early-close trading days, else 16:00 ET)."""
    if date is not None and is_early_close(date, calendar=calendar):
        return EARLY_CLOSE
    return CLOSE


def session(
    time: str,
    date: pd.Timestamp | str | None = None,
    calendar: pd.DatetimeIndex | None = None,
) -> str | None:
    """``"after"`` (at/after effective close), ``"before"`` (before 09:30), else None."""
    if time == "Aft-mkt":
        return "after"
    if time == "Bef-mkt":
        return "before"
    try:
        clock = pd.Timedelta(time)
    except ValueError:
        return None
    close = market_close(date, calendar=calendar)
    if clock >= close:
        return "after"
    if clock < OPEN:
        return "before"
    return None


def reaction_days(earnings: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Each announcement with a known session and the trading day of ``calendar`` that reacts to it.

    Returns ``ticker``, ``date``, ``session`` and ``reaction``. Announcements whose reaction day falls
    outside ``calendar`` are dropped. Effective NYSE early closes (13:00 ET) are applied using
    ``calendar`` to verify trading days.
    """
    if not (calendar.is_monotonic_increasing and calendar.is_unique):
        raise ValueError("calendar must be sorted with unique dates")
    cal_days = calendar.normalize()
    sessions = [
        session(time, date=date, calendar=cal_days)
        for time, date in zip(earnings["time"], earnings["date"], strict=True)
    ]
    out = earnings.assign(session=sessions).dropna(subset=["session"])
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
