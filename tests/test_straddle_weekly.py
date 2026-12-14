import numpy as np
import pandas as pd
import pytest

from volsurf import straddle_monthly as sm
from volsurf.straddle_weekly import (
    BLOCK,
    bootstrap_test,
    build_week,
    build_weeks,
    commission_vol,
    requested_weeks,
)

T = pd.Timestamp
EXP = "2020-02-21"
K = 300.0


def _raw(sheet, strike, req_from, req_to, dates, expiry="02/21/20"):
    rows = []
    for cp in "CP":
        for d in dates:
            rows.append(
                dict(
                    sheet=sheet,
                    ticker=f"SPY US {expiry} {cp}{strike:g} Equity",
                    req_from=req_from,
                    req_to=req_to,
                    date=T(d),
                    bid=1.0,
                    ask=1.1,
                )
            )
    return rows


def test_requested_weeks_one_row_per_pair_and_sheet():
    rows = (
        _raw("19_SPY_01", 300, 20200106, 20200113, ["2020-01-06", "2020-01-13"])
        # the same pair requested again later in the sheet: merged into one week
        + _raw("19_SPY_01", 300, 20200120, 20200127, ["2020-01-21", "2020-01-27"])
        + _raw("19_SPY_01", 305, 20200113, 20200121, ["2020-01-13"])
        # the same pair in another sheet is another week
        + _raw("19_SPY_02", 305, 20200127, 20200203, ["2020-01-27"])
    )
    errors = pd.DataFrame(
        [
            dict(
                sheet="19_SPY_02",
                ticker=f"SPY US 02/21/20 {cp}310 Equity",
                req_from=20200203,
                req_to=20200210,
                error="#N/A Invalid Security",
            )
            for cp in "CP"
        ]
    )
    w = requested_weeks(pd.DataFrame(rows), errors)
    assert len(w) == 4
    first = w[(w["sheet"] == "19_SPY_01") & (w["strike"] == 300)].iloc[0]
    assert (first["req_from"], first["req_to"], first["requests"]) == (T("2020-01-06"), T("2020-01-27"), 2)
    assert set(w.loc[w["strike"] == 305, "sheet"]) == {"19_SPY_01", "19_SPY_02"}
    err = w[w["strike"] == 310].iloc[0]
    assert err["error"] and err["req_to"] == T("2020-02-10")
    assert not w.loc[w["strike"] != 310, "error"].any()
    assert list(w["req_from"]) == sorted(w["req_from"])


def _chain(days, skip=(), forward=300.0, vol=0.2):
    rows = []
    for d in pd.DatetimeIndex(days):
        tau = (T(EXP) - d).days / 365
        for cp in "CP":
            if (d, cp) in skip:
                continue
            mid = float(sm.black76_price(forward, K, tau, 0.0, vol, cp))
            rows.append(dict(ticker=cp, date=d, bid=mid - 0.05, ask=mid + 0.05))
    q = sm.valid_quotes(pd.DataFrame(rows))
    q["expiry"], q["strike"], q["cp"] = T(EXP), K, q["ticker"]
    return q


CAL = pd.bdate_range("2020-01-06", "2020-01-31")
RATE = pd.Series(0.0, index=CAL)


def test_build_week_entry_exit_and_values():
    chain = _chain(CAL, skip={(T("2020-01-06"), "P")})
    out = build_week(chain, CAL, RATE, T(EXP), K, T("2020-01-06"), T("2020-01-13"))
    assert out["status"] == "ok"
    assert out["entry"] == T("2020-01-07")  # first session with both legs valid
    assert out["exit"] == T("2020-01-13")  # last requested session
    assert out["days"] == 6
    assert out["n_valid"] == 5
    assert out["vega_part"] == pytest.approx(0.0, abs=1e-6)
    assert out["c"] == pytest.approx(0.2 / out["vega0"])


def test_build_week_exit_is_last_session_of_range():
    chain = _chain(CAL)
    cal = CAL.drop(T("2020-01-20"))  # holiday on the requested end date
    out = build_week(chain, cal, RATE, T(EXP), K, T("2020-01-13"), T("2020-01-20"))
    assert out["exit"] == T("2020-01-17") and out["days"] == 4 and out["status"] == "ok"


def test_build_week_drops_without_substitution():
    # the put is missing on the exit: dropped even though both legs are valid the day before
    chain = _chain(CAL, skip={(T("2020-01-13"), "P")})
    out = build_week(chain, CAL, RATE, T(EXP), K, T("2020-01-06"), T("2020-01-13"))
    assert out["status"] == "no_exit"
    assert "entry" not in out and "g" not in out


@pytest.mark.parametrize(
    "req_from, req_to, status",
    [
        ("2020-01-07", "2020-01-10", "holding"),  # 3 days
        ("2020-01-06", "2020-01-10", "ok"),  # 4 days
        ("2020-01-06", "2020-01-16", "ok"),  # 10 days
        ("2020-01-06", "2020-01-17", "holding"),  # 11 days
        ("2020-01-06", "2020-01-20", "holding"),  # two-week request
    ],
)
def test_build_week_holding_filter(req_from, req_to, status):
    out = build_week(_chain(CAL), CAL, RATE, T(EXP), K, T(req_from), T(req_to))
    assert out["status"] == status


def test_build_week_no_entry_and_no_rate():
    skip = {(d, "C") for d in CAL[CAL < T("2020-01-13")]}
    out = build_week(_chain(CAL, skip=skip), CAL, RATE, T(EXP), K, T("2020-01-06"), T("2020-01-13"))
    assert out["status"] == "no_entry"
    rate = RATE.copy()
    rate[T("2020-01-08")] = np.nan
    out = build_week(_chain(CAL), CAL, rate, T(EXP), K, T("2020-01-06"), T("2020-01-13"))
    assert out["status"] == "no_rate"


def test_build_weeks_marks_errors():
    weeks = pd.DataFrame(
        dict(
            sheet=["a", "b"],
            expiry=[T(EXP)] * 2,
            strike=[K, K],
            req_from=[T("2020-01-06")] * 2,
            req_to=[T("2020-01-13")] * 2,
            error=[False, True],
            requests=[1, 1],
        )
    )
    out = build_weeks(weeks, _chain(CAL), CAL, RATE)
    assert list(out["status"]) == ["ok", "bbg_error"]


def test_commission_vol():
    # 4 trades x 0.65 USD over 100 shares x 0.5 USD of vega per share and vol point
    assert commission_vol(0.5) == pytest.approx(2.6 / 50)
    assert commission_vol(np.array([0.5, 1.0])) == pytest.approx([0.052, 0.026])


def test_bootstrap_uses_blocks_of_four():
    assert BLOCK == 4
    x = np.random.default_rng(1).normal(size=60)
    assert bootstrap_test(x) == sm.bootstrap_test(x, block=4)
    assert bootstrap_test(x) != sm.bootstrap_test(x, block=3)
    flat = bootstrap_test(np.full(20, 0.3))
    assert flat["lo"] == pytest.approx(0.3) and flat["hi"] == pytest.approx(0.3) and flat["p"] == 0.0
