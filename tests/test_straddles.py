import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from volsurf.straddles import (
    QUOTES_PATH,
    load_quotes,
    quote_implied_vols,
    straddle_implied_vol,
    straddle_pnl,
    straddle_trades,
)


def _price(kind, forward, strike, years, vol):
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * years) / (vol * np.sqrt(years))
    d2 = d1 - vol * np.sqrt(years)
    call = forward * norm.cdf(d1) - strike * norm.cdf(d2)
    return call if kind == "C" else call - forward + strike


def _quotes(forwards=(4010.0, 4030.0), vols=(0.20, 0.21), spread=1.0):
    entry, exit_day, expiry = (
        pd.Timestamp("2023-03-01"),
        pd.Timestamp("2023-03-02"),
        pd.Timestamp("2023-03-31"),
    )
    rows = []
    for strike in (4000.0, 4025.0):
        for day, forward, vol in zip((entry, exit_day), forwards, vols, strict=True):
            years = (expiry - entry).days / 365.0  # same year fraction on both days keeps the test exact
            for kind in "CP":
                mid = _price(kind, forward, strike, years, vol)
                rows.append(
                    {
                        "entry": entry,
                        "date": day,
                        "expiry": expiry,
                        "kind": kind,
                        "strike": strike,
                        "bid": mid - spread / 2,
                        "ask": mid + spread / 2,
                        "iv": 100 * vol,
                    }
                )
    return pd.DataFrame(rows)


def test_trade_picks_the_strike_closest_to_the_forward():
    trades = straddle_trades(_quotes())
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["strike"] == 4000.0  # forward 4010 is closer to 4000 than to 4025
    assert trade["forward0"] == pytest.approx(4010.0) and trade["forward1"] == pytest.approx(4030.0)
    assert trade["half0"] == pytest.approx(1.0) and trade["half1"] == pytest.approx(1.0)
    assert trade["iv0"] == pytest.approx(20.0) and trade["iv1"] == pytest.approx(21.0)
    assert 0 < trade["delta0"] < 0.2  # slightly in the money call side
    assert bool(trade["missing_exit"]) is False


def test_pnl_mid_and_costs():
    trades = straddle_trades(_quotes())
    t = trades.iloc[0]
    gross = t["mid1"] - t["mid0"] - t["delta0"] * (t["forward1"] - t["forward0"])
    long = pd.Series(1.0, index=trades.index)
    assert straddle_pnl(trades, long, "mid").iloc[0] == pytest.approx(gross / t["vega0"])
    assert straddle_pnl(trades, long, "full").iloc[0] == pytest.approx((gross - 2.0) / t["vega0"])
    assert straddle_pnl(trades, -long, "half").iloc[0] == pytest.approx((-gross - 1.0) / t["vega0"])
    assert straddle_pnl(trades, 0 * long, "full").iloc[0] == 0.0
    # a one-point rise of implied vol with a hedged forward move earns about one vol point of vega
    assert 0.8 < gross / t["vega0"] < 1.3


def test_missing_exit_does_not_substitute_contract():
    quotes = _quotes()
    quotes = quotes[
        ~((quotes["strike"] == 4000.0) & (quotes["kind"] == "P") & (quotes["date"] == "2023-03-02"))
    ]
    trades = straddle_trades(quotes)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade.name == pd.Timestamp("2023-03-01")
    assert trade["exit"] == pd.Timestamp("2023-03-02")
    assert trade["strike"] == 4000.0  # selected ex ante on t; 4025 is NOT substituted using t+1
    assert bool(trade["missing_exit"]) is True
    assert trade["forward0"] == pytest.approx(4010.0)
    assert trade["vega0"] > 0
    for col in ("mid1", "half1", "forward1", "iv1"):
        assert pd.isna(trade[col])
    qiv = quote_implied_vols(trades)
    assert qiv["qiv0"].iloc[0] == pytest.approx(20.0, rel=1e-4)
    assert pd.isna(qiv["qiv1"].iloc[0])
    for pos_val in (1.0, -1.0, 0.0):
        pos = pd.Series(pos_val, index=trades.index)
        for execution in ("mid", "half", "full"):
            assert pd.isna(straddle_pnl(trades, pos, execution).iloc[0])


def test_incomplete_entry_contract_is_skipped_ex_ante():
    quotes = _quotes()
    quotes = quotes[
        ~((quotes["strike"] == 4000.0) & (quotes["kind"] == "P") & (quotes["date"] == "2023-03-01"))
    ]
    trades = straddle_trades(quotes)
    assert len(trades) == 1
    assert trades["strike"].tolist() == [4025.0]
    assert trades["missing_exit"].tolist() == [False]


def test_calendar_preserved_and_no_terminal_horizon_fake_entry():
    d0, d1, d2, d3 = pd.bdate_range("2023-03-01", periods=4)
    expiry = pd.Timestamp("2023-03-31")
    rows = []
    # Valid quotes on d0, d2, d3; d1 is completely missing from quotes.
    for day, forward, vol in ((d0, 4010.0, 0.20), (d2, 4020.0, 0.21), (d3, 4030.0, 0.22)):
        years = (expiry - day).days / 365.0
        for kind in "CP":
            mid = _price(kind, forward, 4000.0, years, vol)
            rows.append(
                {
                    "entry": day,
                    "date": day,
                    "expiry": expiry,
                    "kind": kind,
                    "strike": 4000.0,
                    "bid": mid - 0.5,
                    "ask": mid + 0.5,
                    "iv": 100 * vol,
                }
            )
    quotes = pd.DataFrame(rows)
    calendar = pd.DatetimeIndex([d0, d1, d2, d3, pd.Timestamp("2023-03-07")])  # extends beyond quotes
    trades = straddle_trades(quotes, calendar=calendar)
    # d0 pairs with next calendar session d1 (missing exit, NOT bridged to d2);
    # d2 pairs with d3 (complete); d3 is NOT entered because its next session is past the quote horizon.
    assert trades.index.tolist() == [d0, d2]
    assert trades["exit"].tolist() == [d1, d3]
    assert trades["missing_exit"].tolist() == [True, False]
    assert pd.isna(trades.loc[d0, "mid1"])
    assert pd.notna(trades.loc[d2, "mid1"])


def test_invalid_quotes_on_final_session_flag_missing_exit_without_fake_entry():
    quotes = _quotes()
    # Cross all quotes on 2023-03-02 so the session is present in quotes but has no valid exit.
    quotes.loc[quotes["date"] == "2023-03-02", "ask"] = quotes.loc[quotes["date"] == "2023-03-02", "bid"] - 1
    calendar = pd.DatetimeIndex(["2023-03-01", "2023-03-02"])
    trades = straddle_trades(quotes, calendar=calendar)
    assert trades.index.tolist() == [pd.Timestamp("2023-03-01")]
    assert trades["exit"].tolist() == [pd.Timestamp("2023-03-02")]
    assert trades["missing_exit"].tolist() == [True]


@pytest.mark.slow
def test_real_quotes():
    if not QUOTES_PATH.exists():
        pytest.skip(f"{QUOTES_PATH} not available")
    trades = straddle_trades(load_quotes())
    assert len(trades) > 1400
    assert trades.index.is_unique
    assert (trades["exit"] > trades.index).all()
    assert trades["vega0"].gt(0).all()
    assert ((trades["expiry"] - trades.index).dt.days.between(20, 45)).all()


def test_straddle_implied_vol_round_trip():
    price = _price("C", 4010.0, 4000.0, 0.1, 0.22) + _price("P", 4010.0, 4000.0, 0.1, 0.22)
    assert straddle_implied_vol(price, 4010.0, 4000.0, 0.1) == pytest.approx(22.0, rel=1e-6)
    assert np.isnan(straddle_implied_vol(1.0, 4010.0, 4000.0, 0.1))  # below intrinsic value
    trades = straddle_trades(_quotes())
    out = quote_implied_vols(trades)
    assert out["qiv0"].iloc[0] == pytest.approx(20.0, rel=1e-4)  # the synthetic quotes are priced at 20 %


def test_economics_scripts_report_missing_and_exclude_from_denominators():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def load_script(name: str):
        spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    backtest = load_script("straddle_backtest")
    vrp = load_script("vrp_sizing")

    idx = pd.bdate_range("2023-03-01", periods=4)
    pnl = pd.Series([0.2, np.nan, -0.1, 0.3], index=idx)
    pos = pd.Series([1.0, 1.0, 0.0, -1.0], index=idx)
    row = backtest.stats_row(pnl, pos)
    assert row["days"] == 3
    assert row["missing"] == 1
    assert row["trades"] == 2  # excludes the missing day even though pos=1 there
    assert row["mean"] == pytest.approx((0.2 - 0.1 + 0.3) / 3)

    all_missing = backtest.stats_row(pd.Series([np.nan, np.nan], index=idx[:2]), pos.iloc[:2])
    assert all_missing["days"] == 0 and all_missing["missing"] == 2 and all_missing["trades"] == 0

    s = vrp.summary(pnl)
    assert s["days"] == 3
    assert s["missing"] == 1
    assert s["mean"] == pytest.approx((0.2 - 0.1 + 0.3) / 3)
    s_empty = vrp.summary(pd.Series([np.nan], index=idx[:1]))
    assert s_empty["days"] == 0 and s_empty["missing"] == 1 and pd.isna(s_empty["mean"])


def test_default_calendar_keeps_session_with_only_invalid_quotes():
    quotes = _quotes()
    next_day = quotes["date"].max()
    later = quotes.loc[quotes["date"] == next_day].copy()
    later["date"] += pd.Timedelta(days=1)
    quotes.loc[quotes["date"] == next_day, "bid"] = 0.0
    trades = straddle_trades(pd.concat([quotes, later]))
    assert trades["exit"].tolist() == [next_day]
    assert trades["missing_exit"].all()
