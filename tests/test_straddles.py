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


def test_incomplete_contracts_are_skipped():
    quotes = _quotes()
    quotes = quotes[
        ~((quotes["strike"] == 4000.0) & (quotes["kind"] == "P") & (quotes["date"] == "2023-03-02"))
    ]
    assert straddle_trades(quotes)["strike"].tolist() == [4025.0]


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
