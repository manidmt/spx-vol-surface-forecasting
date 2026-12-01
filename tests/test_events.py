import pandas as pd
import pytest

from volsurf.events import (
    CLOSE,
    EARLY_CLOSE,
    EARNINGS_PATH,
    is_early_close,
    load_earnings,
    market_close,
    reaction_counts,
    reaction_days,
    session,
)


@pytest.mark.parametrize(
    ("time", "expected"),
    [
        ("16:30:00", "after"),
        ("16:00:00", "after"),
        ("Aft-mkt", "after"),
        ("07:00:00", "before"),
        ("09:29:00", "before"),
        ("Bef-mkt", "before"),
        ("09:30:00", None),
        ("12:00:00", None),
        ("14:00:00", None),
        ("", None),
        ("Tentative", None),
    ],
)
def test_session(time, expected):
    assert session(time) == expected


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        # July 3 (Mon-Thu trading days, 2013+)
        ("2023-07-03", True),  # Mon
        ("2018-07-03", True),  # Tue
        ("2024-07-03", True),  # Wed
        ("2025-07-03", True),  # Thu
        ("2013-07-03", True),  # Wed (rule change from 2013)
        ("2013-07-05", False),  # Fri (regular full session from 2013)
        # July 3 non-trading days (Fri observed holiday, weekend)
        ("2020-07-03", False),  # Fri (observed Jul 4)
        ("2026-07-03", False),  # Fri (observed Jul 4)
        ("2021-07-03", False),  # Sat
        ("2022-07-03", False),  # Sun
        # Pre-2013 historical Independence Day rule (Thu Jul 4 -> Fri Jul 5 early close)
        ("2002-07-03", False),  # Wed
        ("2002-07-05", True),  # Fri
        ("2008-07-03", True),  # Thu
        # Day after Thanksgiving (Black Friday: Fri Nov 23-29)
        ("2018-11-23", True),
        ("2023-11-24", True),
        ("2024-11-29", True),
        ("2024-11-22", False),  # Friday before Thanksgiving
        ("2024-11-28", False),  # Thanksgiving Thursday
        # December 24 (Mon-Thu trading days)
        ("2018-12-24", True),  # Mon
        ("2024-12-24", True),  # Tue
        ("2025-12-24", True),  # Wed
        ("2026-12-24", True),  # Thu
        ("2021-12-24", False),  # Fri (observed Christmas)
        ("2022-12-24", False),  # Sat
        ("2023-12-24", False),  # Sun
        # Pre-2005 historical Christmas / Y2K exceptions
        ("1997-12-24", False),
        ("1997-12-26", True),
        ("1999-12-31", True),
        # Regular trading day
        ("2024-07-02", False),
    ],
)
def test_is_early_close_and_market_close(date, expected):
    assert is_early_close(date) is expected
    assert market_close(date) == (EARLY_CLOSE if expected else CLOSE)


def test_early_close_calendar_and_session():
    calendar = pd.DatetimeIndex(["2024-07-02", "2024-07-03", "2024-07-05"])
    assert is_early_close("2024-07-03", calendar=calendar) is True
    assert is_early_close("2024-07-03", calendar=pd.DatetimeIndex(["2024-07-02", "2024-07-05"])) is False

    assert session("13:00:00", date="2024-07-03", calendar=calendar) == "after"
    assert session("14:00:00", date="2024-07-03", calendar=calendar) == "after"
    assert session("12:59:00", date="2024-07-03", calendar=calendar) is None
    assert session("09:29:00", date="2024-07-03", calendar=calendar) == "before"
    assert session("14:00:00", date="2024-07-02", calendar=calendar) is None
    # If the date is absent from the trading calendar, do not classify as an early close.
    assert session("14:00:00", date="2024-12-24", calendar=calendar) is None


def test_reaction_days_and_counts():
    calendar = pd.DatetimeIndex(["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08"])
    earnings = pd.DataFrame(
        {
            "ticker": ["A", "B", "C", "D", "E", "F"],
            "date": pd.to_datetime(
                ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08"]
            ),
            "time": ["16:30:00", "07:00:00", "Aft-mkt", "Bef-mkt", "", "17:00:00"],
        }
    )
    out = reaction_days(earnings, calendar)
    # after the close of Jul 3 -> Jul 5 (Jul 4 holiday); before the open on the Jul 4 holiday -> Jul 5;
    # no time -> dropped; after the close of the last day -> no reaction day inside the calendar
    assert out["ticker"].tolist() == ["A", "B", "C", "D"]
    assert out["reaction"].tolist() == list(
        pd.to_datetime(["2024-07-02", "2024-07-02", "2024-07-05", "2024-07-05"])
    )
    counts = reaction_counts(earnings, calendar)
    assert counts.tolist() == [0, 2, 0, 2, 0]
    with pytest.raises(ValueError, match="sorted"):
        reaction_days(earnings, calendar[::-1])


def test_reaction_days_early_closes():
    calendar = pd.DatetimeIndex(
        [
            "2024-07-02",
            "2024-07-03",
            "2024-07-05",
            "2024-11-27",
            "2024-11-29",
            "2024-12-02",
            "2024-12-23",
            "2024-12-24",
            "2024-12-26",
            "2026-07-02",
            "2026-07-06",
        ]
    )
    earnings = pd.DataFrame(
        {
            "ticker": ["JUL3_AFTER", "JUL3_MID", "REG_MID", "BF_AFTER", "XMAS_AFTER", "HOL_2026"],
            "date": pd.to_datetime(
                [
                    "2024-07-03",
                    "2024-07-03",
                    "2024-07-02",
                    "2024-11-29",
                    "2024-12-24",
                    "2026-07-03",
                ]
            ),
            "time": ["14:00:00", "12:30:00", "14:00:00", "13:00:00", "15:15:00", "14:00:00"],
        }
    )
    out = reaction_days(earnings, calendar)
    assert out["ticker"].tolist() == ["JUL3_AFTER", "BF_AFTER", "XMAS_AFTER"]
    assert out["session"].tolist() == ["after", "after", "after"]
    assert out["reaction"].tolist() == list(pd.to_datetime(["2024-07-05", "2024-12-02", "2024-12-26"]))


@pytest.mark.slow
def test_load_earnings_real_file():
    if not EARNINGS_PATH.exists():
        pytest.skip(f"{EARNINGS_PATH} not available")
    earnings = load_earnings()
    assert earnings["ticker"].nunique() == 10
    assert (earnings["time"] == "").sum() == 155
    sessions = earnings["time"].map(session)
    assert sessions.eq("after").sum() == 717 and sessions.eq("before").sum() == 158
