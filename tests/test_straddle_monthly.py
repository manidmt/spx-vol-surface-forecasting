import numpy as np
import pandas as pd
import pytest

from volsurf.straddle_monthly import (
    TENORS,
    asof_fill,
    black76_delta,
    black76_iv,
    black76_price,
    black76_vega,
    block_bootstrap_means,
    bootstrap_test,
    build_rolls,
    choose_exit,
    forecast_signal,
    front_future_half_spread,
    future_month,
    hedge_pnl,
    hedge_trades,
    is_standard_expiry,
    median_reversion_signal,
    net_pnl,
    parity_forward,
    positions,
    reversal_signal,
    roll_dates,
    roll_result,
    select_contract,
    valid_quotes,
    value_path,
    verdict,
)

T = pd.Timestamp


# --- pricing -------------------------------------------------------------------------------


def test_parity_forward_recovers_forward():
    f, k, tau, r, vol = 105.0, 100.0, 0.25, 0.04, 0.2
    c = black76_price(f, k, tau, r, vol, "C")
    p = black76_price(f, k, tau, r, vol, "P")
    assert parity_forward(k, c, p, r, tau) == pytest.approx(f, abs=1e-10)


@pytest.mark.parametrize("cp", ["C", "P"])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_black76_iv_round_trip(cp, vol, strike):
    price = black76_price(100.0, strike, 0.3, 0.03, vol, cp)
    iv = black76_iv(price, 100.0, strike, 0.3, 0.03, cp)
    assert black76_price(100.0, strike, 0.3, 0.03, iv, cp) == pytest.approx(price, abs=1e-10)
    if black76_vega(100.0, strike, 0.3, 0.03, vol) > 1e-6:  # vol is identifiable
        assert iv == pytest.approx(vol, abs=1e-8)


def test_black76_iv_nan_outside_bounds():
    assert np.isnan(black76_iv(-1.0, 100.0, 100.0, 0.25, 0.0, "C"))
    assert np.isnan(black76_iv(150.0, 100.0, 100.0, 0.25, 0.0, "C"))


def test_delta_and_vega_match_finite_differences():
    f, k, tau, r, vol = 101.0, 100.0, 0.25, 0.03, 0.22
    h = 1e-4
    for cp in ("C", "P"):
        dp = (black76_price(f + h, k, tau, r, vol, cp) - black76_price(f - h, k, tau, r, vol, cp)) / (2 * h)
        # delta in forward contracts = option sensitivity / forward-contract sensitivity exp(-r tau)
        assert black76_delta(f, k, tau, vol, cp) == pytest.approx(dp * np.exp(r * tau), rel=1e-6)
    dv = (black76_price(f, k, tau, r, vol + h, "C") - black76_price(f, k, tau, r, vol - h, "C")) / (2 * h)
    assert black76_vega(f, k, tau, r, vol) == pytest.approx(dv * 0.01, rel=1e-6)


# --- hedge ---------------------------------------------------------------------------------


def test_hedge_pnl_hand_computed():
    path = pd.DataFrame(
        {"F": [100.0, 102.0, 101.0], "delta": [0.1, -0.2, 0.5], "r": [0.0, 0.0, 0.0], "tau": [0.3, 0.2, 0.1]}
    )
    pnl, held = hedge_pnl(path)
    assert pnl == pytest.approx(-0.1 * 2 - (-0.2) * (-1))
    np.testing.assert_allclose(held, [0.1, -0.2])
    np.testing.assert_allclose(hedge_trades(held), [0.1, 0.3, 0.2])


def test_hedge_pnl_discounts_at_next_day_and_carries_failed_delta():
    path = pd.DataFrame(
        {
            "F": [100.0, 101.0, 103.0],
            "delta": [0.5, np.nan, 0.0],
            "r": [0.05, 0.05, 0.05],
            "tau": [0.5, 0.4, 0.3],
        }
    )
    pnl, held = hedge_pnl(path)
    expected = -0.5 * 1 * np.exp(-0.05 * 0.4) - 0.5 * 2 * np.exp(-0.05 * 0.3)
    assert pnl == pytest.approx(expected)
    np.testing.assert_allclose(held, [0.5, 0.5])


def _synthetic_path(forwards, dates, expiry, strike, vol, rate=0.0):
    tau = (expiry - dates).days.to_numpy() / 365.0
    c = black76_price(forwards, strike, tau, rate, vol, "C")
    p = black76_price(forwards, strike, tau, rate, vol, "P")
    legs = pd.DataFrame({"mid_C": c, "mid_P": p, "half_C": 0.5, "half_P": 0.5}, index=dates)
    return value_path(legs, pd.Series(rate, index=dates), expiry, strike)


def test_constant_forward_loses_exactly_the_time_decay():
    dates = pd.bdate_range("2020-01-02", periods=22)
    expiry, strike, vol = T("2020-04-17"), 3000.0, 0.2
    path = _synthetic_path(np.full(len(dates), 3000.0), dates, expiry, strike, vol)
    res = roll_result(path)
    assert path["F"].to_numpy() == pytest.approx(3000.0)
    assert path["iv"].to_numpy() == pytest.approx(20.0)
    expected = (path["mid_C"].iloc[-1] + path["mid_P"].iloc[-1]) - (
        path["mid_C"].iloc[0] + path["mid_P"].iloc[0]
    )
    assert res["G"] == pytest.approx(expected)
    assert res["G"] < 0
    assert res["vega_part"] == pytest.approx(0.0, abs=1e-8)
    assert res["c"] == pytest.approx(2.0 / res["vega0"])  # 0.5 * 2 legs * (entry + exit)


def test_delta_hedge_replicates_when_realised_equals_implied():
    rng = np.random.default_rng(1)
    n, vol, dt = 4000, 0.2, 1 / 365
    dates = pd.date_range("2020-01-01", periods=n + 1, freq="D")
    expiry = dates[-1] + pd.Timedelta(days=60)
    shocks = rng.standard_normal(n)
    f = 100 * np.exp(np.concatenate([[0.0], np.cumsum(vol * np.sqrt(dt) * shocks - 0.5 * vol**2 * dt)]))
    path = _synthetic_path(f, dates, expiry, 100.0, vol)
    res = roll_result(path)
    # the hedged straddle replicates up to discretisation error: tiny next to its unhedged move
    assert abs(res["g"]) < 0.05 * abs(res["unhedged"]) + 0.5


# --- rules ---------------------------------------------------------------------------------


def test_standard_expiry():
    assert is_standard_expiry(T("2015-03-20"))  # third Friday
    assert is_standard_expiry(T("2014-12-20"))  # Saturday after it
    assert is_standard_expiry(T("2019-04-18"))  # Thursday (Good Friday)
    assert not is_standard_expiry(T("2015-03-27"))
    assert not is_standard_expiry(T("2015-03-13"))


def test_roll_dates_first_session_of_month():
    cal = pd.DatetimeIndex(
        ["2020-01-03", "2020-01-06", "2020-02-03", "2020-02-04", "2020-03-02", "2020-04-01"]
    )
    out = roll_dates(cal, "2020-01", "2020-03")
    assert list(out) == [T("2020-01-03"), T("2020-02-03"), T("2020-03-02")]


def _chain(rows, date):
    out = []
    for expiry, strike, cps in rows:
        for cp in cps:
            out.append({"date": T(date), "expiry": T(expiry), "strike": strike, "cp": cp})
    return pd.DataFrame(out)


def test_select_expiry_window_target_and_tie():
    t = "2020-01-02"
    # 2020-03-20: 78 days; 2020-04-17: 106 days -> equidistant from 92? use target 91: 13 vs 15
    chain = _chain([("2020-03-20", 3200, "CP"), ("2020-04-17", 3200, "CP"), ("2020-06-19", 3200, "CP")], t)
    assert select_contract(chain, T(t), 3210, TENORS["3M"]) == (T("2020-03-20"), 3200.0)
    # a tie (same distance to target) goes to the earlier expiry
    tenor = TENORS["3M"].__class__(target=92, lo=56, hi=135, node=("3MTH", 100.0))
    assert select_contract(chain, T(t), 3210, tenor) == (T("2020-03-20"), 3200.0)
    # outside the window -> nothing
    far = _chain([("2020-06-19", 3200, "CP")], t)  # 169 days
    assert select_contract(far, T(t), 3210, TENORS["3M"]) is None
    assert select_contract(far, T(t), 3210, TENORS["6M"]) == (T("2020-06-19"), 3200.0)


def test_select_expiry_needs_both_legs_and_standard_date():
    t = "2020-01-02"
    chain = _chain([("2020-04-17", 3200, "C"), ("2020-05-15", 3200, "CP"), ("2020-04-09", 3200, "CP")], t)
    # 04-17 has only a call, 04-09 is not a standard expiry: the 05-15 contract is chosen
    assert select_contract(chain, T(t), 3200, TENORS["3M"]) == (T("2020-05-15"), 3200.0)


def test_select_strike_closest_tie_lower_and_needs_both_legs():
    t = "2020-01-02"
    chain = _chain([("2020-04-17", 3200, "CP"), ("2020-04-17", 3225, "CP"), ("2020-04-17", 3210, "C")], t)
    assert select_contract(chain, T(t), 3212.5, TENORS["3M"]) == (T("2020-04-17"), 3200.0)
    assert select_contract(chain, T(t), 3213, TENORS["3M"]) == (T("2020-04-17"), 3225.0)


def test_choose_exit_rules():
    cal = pd.DatetimeIndex(["2020-02-03", "2020-02-04", "2020-02-05"])
    assert choose_exit(pd.DatetimeIndex(["2020-02-03"]), cal, T("2020-02-03")) == (T("2020-02-03"), 0)
    assert choose_exit(pd.DatetimeIndex(["2020-02-04"]), cal, T("2020-02-03")) == (T("2020-02-04"), 1)
    assert choose_exit(pd.DatetimeIndex(["2020-02-05"]), cal, T("2020-02-03")) == (None, -1)


def _quotes_for(dates, expiry, strike, vol=0.2, forward=3000.0, skip=()):
    rows = []
    for d in dates:
        tau = (T(expiry) - d).days / 365
        for cp in "CP":
            if (d, cp) in skip:
                continue
            mid = float(black76_price(forward, strike, tau, 0.0, vol, cp))
            rows.append(dict(ticker=f"{cp}{strike}", date=d, bid=mid - 0.5, ask=mid + 0.5))
    q = valid_quotes(pd.DataFrame(rows))
    q["expiry"], q["strike"] = T(expiry), float(strike)
    q["cp"] = q["ticker"].str[0]
    return q


def test_build_rolls_exit_shift_and_drop():
    jan = list(pd.bdate_range("2020-01-02", "2020-01-31"))
    feb = list(pd.bdate_range("2020-02-03", "2020-02-28"))
    mar = list(pd.bdate_range("2020-03-02", "2020-03-31"))
    apr = [T("2020-04-01"), T("2020-04-02")]
    days = jan + feb + mar + apr
    skip = {(T("2020-02-03"), "P"), (T("2020-04-01"), "C"), (T("2020-04-02"), "P"), (T("2020-01-15"), "C")}
    chain = _quotes_for(days, "2020-04-17", 3000, skip=skip)
    chain = pd.concat([chain, _quotes_for(days, "2020-06-19", 3000)])
    close = pd.Series(3000.0, index=pd.DatetimeIndex(days))
    rate = pd.Series(0.0, index=pd.DatetimeIndex(days))
    out = build_rolls(chain, close, rate, TENORS["3M"], "2020-01", "2020-04")
    # January: exit on 02-03 lacks the put -> next session 02-04
    assert out.loc["2020-01-02", "status"] == "ok"
    assert out.loc["2020-01-02", "exit"] == T("2020-02-04")
    assert out.loc["2020-01-02", "exit_shift"] == 1
    assert (
        out.loc["2020-01-02", "n_valid"] == len(jan) - 1 + 1
    )  # 01-15 missing a leg; 02-03 not valid, 02-04 exit
    # February: the 04-17 put is missing on 02-03 and 06-19 (137 days) is outside the window
    assert out.loc["2020-02-03", "status"] == "no_contract"
    # March: expiry 2020-06-19 (109 days) is closest to 91 inside the window
    assert out.loc["2020-03-02", "expiry"] == T("2020-06-19")
    assert out.loc["2020-03-02", "exit"] == T("2020-04-01")
    # April: 06-19 is selected but there is no following roll date -> no exit
    assert out.loc["2020-04-01", "status"] == "no_exit"
    assert out.loc["2020-04-01", "expiry"] == T("2020-06-19")


def test_build_rolls_drops_when_exit_and_next_session_missing():
    days = list(pd.bdate_range("2020-01-02", "2020-02-07"))
    skip = {(T("2020-02-03"), "P"), (T("2020-02-04"), "C")}
    chain = _quotes_for(days, "2020-04-17", 3000, skip=skip)
    close = pd.Series(3000.0, index=pd.DatetimeIndex(days))
    rate = pd.Series(0.0, index=pd.DatetimeIndex(days))
    out = build_rolls(chain, close, rate, TENORS["3M"], "2020-01", "2020-01")
    assert out.loc["2020-01-02", "status"] == "no_exit"
    assert out.loc["2020-01-02", "exit_shift"] == -1


def test_valid_quotes_filters_and_dedups():
    q = pd.DataFrame(
        {
            "ticker": ["a", "a", "b", "c", "d"],
            "date": [T("2020-01-02")] * 5,
            "bid": [1.0, 1.0, 0.0, 2.0, 1.0],
            "ask": [1.2, 1.2, 0.5, 1.9, 1.0],
        }
    )
    out = valid_quotes(q)
    assert out["ticker"].tolist() == ["a", "d"]
    assert out["half"].tolist() == pytest.approx([0.1, 0.0])


# --- signals, P&L and inference -----------------------------------------------------------


def test_signals():
    idx = pd.bdate_range("2020-01-01", periods=5)
    node = ("3MTH", 100.0)
    cols = pd.MultiIndex.from_tuples([node])
    actual = pd.DataFrame([[20.0], [21.0], [19.0], [19.5], [22.0]], index=idx, columns=cols)
    preds = pd.DataFrame([[0.0], [20.5], [21.5], [19.0], [23.0]], index=idx, columns=cols)
    f = forecast_signal(preds, actual, node)
    # f_t = pred for t+1 minus actual at t
    assert f.iloc[0] == pytest.approx(20.5 - 20.0)
    assert f.iloc[2] == pytest.approx(19.0 - 19.0)
    assert np.isnan(f.iloc[-1])
    assert reversal_signal(actual, node).iloc[1] == pytest.approx(-1.0)
    mr = median_reversion_signal(actual, node, window=3)
    assert mr.iloc[2] == pytest.approx(20.0 - 19.0)
    assert np.isnan(mr.iloc[1])
    s = positions(f, idx)
    assert s.tolist() == [1.0, 1.0, 0.0, 1.0, 0.0]


def test_net_pnl():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-02-03", "2020-03-02", "2020-04-01"])
    rolls = pd.DataFrame(
        {
            "status": ["ok", "ok", "ok", "no_exit"],
            "g": [1.0, -2.0, 0.5, np.nan],
            "c": [0.1, 0.2, 0.3, np.nan],
        },
        index=idx,
    )
    s = pd.Series([1.0, -1.0, 0.0, 1.0], index=idx)
    out = net_pnl(rolls, s)
    assert out.iloc[:3].tolist() == pytest.approx([0.9, 1.8, 0.0])
    assert np.isnan(out.iloc[3])


def test_block_bootstrap():
    x = np.arange(10.0)
    m = block_bootstrap_means(x, block=3, n_boot=500, seed=0)
    assert m.shape == (500,)
    assert np.all((m >= 0) & (m <= 9))
    np.testing.assert_array_equal(m, block_bootstrap_means(x, block=3, n_boot=500, seed=0))
    # constant series: every resample has the same mean
    assert np.allclose(block_bootstrap_means(np.full(7, 2.0), n_boot=50), 2.0)
    r = bootstrap_test(np.full(20, 1.0), n_boot=100)
    assert r["p"] == 0.0 and r["lo"] == pytest.approx(1.0)
    r = bootstrap_test(np.full(20, -1.0), n_boot=100)
    assert r["p"] == 1.0


def test_block_bootstrap_resamples_contiguous_blocks():
    x = np.arange(9.0) * 10
    rng_means = block_bootstrap_means(x, block=3, n_boot=1, seed=3)
    rng = np.random.default_rng(3)
    starts = rng.integers(0, 7, size=(1, 3))
    expected = np.concatenate([x[s : s + 3] for s in starts[0]]).mean()
    assert rng_means[0] == pytest.approx(expected)


def test_verdict():
    assert verdict(0.1, 0.5, 0.01) == "confirmed"
    assert verdict(0.1, 0.5, 0.06) == "not confirmed"
    assert verdict(-0.5, -0.1, 0.9) == "rejected"
    assert verdict(-0.1, 0.5, 0.3) == "not confirmed"


# --- market data helpers ------------------------------------------------------------------


def test_asof_fill_tolerance():
    s = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2020-01-01", "2020-01-10"]))
    out = asof_fill(s, pd.DatetimeIndex(["2020-01-03", "2020-01-08", "2020-01-10"]), 5)
    assert out.iloc[0] == 1.0 and np.isnan(out.iloc[1]) and out.iloc[2] == 2.0


def test_future_month_and_front_half_spread():
    assert future_month("ESH08 Index") == ("ES", 2008, 3)
    assert future_month("ESZ6 Index") == ("ES", 2026, 12)
    assert future_month("DFWU25 Index") == ("DFW", 2025, 9)
    assert future_month("SPX Index") is None
    d1, d2 = T("2020-03-12"), T("2020-03-23")
    bands = pd.DataFrame(
        {
            "ticker": ["ESH20 Index"] * 2 + ["ESM20 Index"] * 4,
            "date": [d1, d1, d1, d1, d2, d2],
            "field": ["PX_BID", "PX_ASK"] * 3,
            "value": [100.0, 100.5, 101.0, 102.0, 90.0, 90.25],
        }
    )
    h = front_future_half_spread(bands, "ES")
    assert h[d1] == pytest.approx(0.25) and h[d2] == pytest.approx(0.125)
