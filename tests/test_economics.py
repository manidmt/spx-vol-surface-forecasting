import numpy as np
import pandas as pd
import pytest

from volsurf.economics import bs_vega, forecast_change, positions, realised_change, trade_summary

POINT = ("30DAY", 100.0)


def _frames():
    index = pd.bdate_range("2020-01-01", periods=6)
    columns = pd.MultiIndex.from_tuples([POINT], names=["tenor", "moneyness"])
    actual = pd.DataFrame([20.0, 21.0, 20.5, 20.5, 22.0, 21.0], index=index, columns=columns)
    preds = pd.DataFrame([np.nan, 20.5, 21.5, 20.0, 21.0, 22.5], index=index, columns=columns)
    return actual, preds


def test_signal_and_realised_change():
    actual, preds = _frames()
    f = forecast_change(preds.iloc[1:], actual, POINT)
    np.testing.assert_allclose(f, [0.5, 0.5, -0.5, 0.5, 0.5])
    np.testing.assert_allclose(realised_change(actual, POINT, f.index), [1.0, -0.5, 0.0, 1.5, -1.0])


def test_trade_summary_by_hand():
    f = pd.Series([0.5, 0.5, -0.5, 0.5, 0.5])
    realised = pd.Series([1.0, -0.5, 0.0, 1.5, -1.0])
    out = trade_summary(f, realised)
    # positions +1 +1 -1 +1 +1: P&L 1, -0.5, 0, 1.5, -1 = 1.0; turnover 1 + 0 + 2 + 2 + 0 = 5
    assert out["mean_pnl"] == pytest.approx(0.2)
    assert out["break_even"] == pytest.approx(0.2)
    assert out["turnover_per_day"] == pytest.approx(1.0)
    assert out["hit_rate"] == pytest.approx(2 / 5)  # day 3 has no move, so it is not a hit
    assert out["days"] == 5 and out["trading_days"] == 5


def test_positions_threshold_is_ex_ante():
    f = pd.Series([1.0, -2.0, 3.0, -0.5, 4.0, 0.1])
    out = positions(f, quantile=0.5, window=3)
    # threshold for day 3: median(|1|, |2|, |3|) = 2 -> 0.5 does not trade; day 4: median(2, 3, 0.5) = 2
    np.testing.assert_array_equal(out, [0, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(positions(f), np.sign(f))
    with pytest.raises(ValueError):
        positions(f, quantile=1.0)


def test_trade_summary_skips_missing_days():
    f = pd.Series([1.0, np.nan, 1.0])
    realised = pd.Series([0.5, 2.0, np.nan])
    out = trade_summary(f, realised)
    assert out["days"] == 1 and out["mean_pnl"] == pytest.approx(0.5)


def test_bs_vega():
    # ATM, one year, 20 % vol: S * phi(0.1) * 1 / 100
    assert bs_vega(100.0, 100.0, 1.0, 0.2) == pytest.approx(100 * 0.3969525 / 100, rel=1e-5)
    eps = 1e-5
    from scipy.stats import norm

    def price(vol):
        d1 = (np.log(100 / 90) + 0.5 * vol**2 * 0.25) / (vol * 0.5)
        return 100 * norm.cdf(d1) - 90 * norm.cdf(d1 - vol * 0.5)

    numeric = (price(0.25 + eps) - price(0.25 - eps)) / (2 * eps) / 100
    assert bs_vega(100.0, 90.0, 0.25, 0.25) == pytest.approx(numeric, rel=1e-6)
