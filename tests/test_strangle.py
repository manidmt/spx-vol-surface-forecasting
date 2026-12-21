import numpy as np
import pandas as pd
import pytest

from volsurf import straddle_monthly as sm
from volsurf import strangle as st

EXPIRY = pd.Timestamp("2021-06-18")
DAYS = pd.bdate_range("2021-04-01", "2021-05-04")


def quotes(vol=0.2, half=0.5, path=None):
    """Flat-smile chain: strangle 95/105 and an at-the-money pair, one row per leg and day."""
    forward = pd.Series(100.0 if path is None else path, index=DAYS)
    rows = []
    for d, f in forward.items():
        tau = (EXPIRY - d).days / 365
        for cp, k in (("P", 95.0), ("C", 105.0), ("C", 100.0), ("P", 100.0)):
            mid = float(sm.black76_price(f, k, tau, 0.01, vol, cp))
            rows.append({"date": d, "expiry": EXPIRY, "cp": cp, "strike": k, "mid": mid, "half": half})
    q = pd.DataFrame(rows)
    q["ticker"] = q["cp"] + q["strike"].astype(str)
    return q, forward, pd.Series(0.01, index=DAYS)


def run(chain, rate):
    rolls = sm.roll_dates(DAYS, "2021-04", "2021-05")
    pairs = pd.DataFrame({"expiry": EXPIRY, "put": 95.0, "call": 105.0}, index=rolls[:1])
    return st.strangle_rolls(pairs, chain, DAYS, rolls, rate).iloc[0]


def test_forward_and_vol_are_recovered_from_the_quotes():
    chain, forward, rate = quotes(path=np.linspace(97, 104, len(DAYS)))
    f = st.atm_forward(chain, EXPIRY, rate)
    np.testing.assert_allclose(f, forward, rtol=1e-9)
    row = run(chain, rate)
    assert row["status"] == "ok" and row["exit"] == pd.Timestamp("2021-05-03")
    assert row["iv0"] == pytest.approx(20) and row["vega_part"] == pytest.approx(0, abs=1e-6)
    assert row["c"] == pytest.approx(4 * 0.5 / row["vega0"])


def test_hedged_pnl_is_the_time_decay_when_nothing_moves():
    chain, _, rate = quotes()
    still = run(chain, rate)
    first, last = (
        chain[(chain["date"] == d) & (chain["strike"] != 100)]["mid"].sum() for d in (DAYS[0], still["exit"])
    )
    assert still["g"] == pytest.approx((last - first) / still["vega0"])
    assert still["g"] < 0


def test_a_missing_leg_drops_the_month():
    chain, _, rate = quotes()
    call = (chain["strike"] == 105) & (chain["cp"] == "C")
    assert run(chain[~(call & (chain["date"] >= "2021-05-03"))], rate)["status"] == "no_exit"
    assert run(chain[~(call & (chain["date"] == DAYS[0]))], rate)["status"] == "no_entry"
    late = run(chain[~(call & (chain["date"] == "2021-05-03"))], rate)
    assert late["status"] == "ok" and late["exit_shift"] == 1


def test_monthly_pairs_need_both_legs_requested_from_the_roll_date():
    panel = pd.DataFrame(
        {
            "ticker": ["a", "b", "c", "d", "e"],
            "req_from": ["20210401", "20210401", "20210503", "20210505", "20210401"],
            "req_to": ["20210503", "20210503", "20210601", "20210601", "20210401"],
            "expiry": EXPIRY,
            "cp": ["P", "C", "P", "C", "C"],
            "strike": [95.0, 105.0, 96.0, 106.0, 104.0],
        }
    )
    pairs = st.monthly_pairs(panel, pd.DatetimeIndex(["2021-04-01", "2021-05-03"]))
    assert pairs.iloc[0][["put", "call"]].tolist() == [95.0, 105.0]
    assert pairs.iloc[1].isna().all()
