import pandas as pd
import pytest

from volsurf.events import EARNINGS_PATH, load_earnings, reaction_counts, reaction_days, session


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
        ("", None),
        ("Tentative", None),
    ],
)
def test_session(time, expected):
    assert session(time) == expected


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


@pytest.mark.slow
def test_load_earnings_real_file():
    if not EARNINGS_PATH.exists():
        pytest.skip(f"{EARNINGS_PATH} not available")
    earnings = load_earnings()
    assert earnings["ticker"].nunique() == 10
    assert (earnings["time"] == "").sum() == 155
    sessions = earnings["time"].map(session)
    assert sessions.eq("after").sum() == 717 and sessions.eq("before").sum() == 158
