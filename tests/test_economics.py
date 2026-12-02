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
    # full-calendar positions [1, 0, 0] -> turnover [1, 1, 0], total 2 over 1 evaluated day
    assert out["days"] == 1 and out["missing"] == 2
    assert out["mean_pnl"] == pytest.approx(0.5)
    assert out["turnover_per_day"] == pytest.approx(2.0)
    assert out["break_even"] == pytest.approx(0.25)


def test_trade_summary_turnover_on_complete_calendar_with_missing_signal_or_realised():
    idx = pd.bdate_range("2022-09-19", periods=3)
    # Missing signal between two +1 positions: positions [+1, 0, +1] -> turnover [1, 1, 1] = 3
    out_sig = trade_summary(pd.Series([1.0, np.nan, 1.0], index=idx), pd.Series([1.0, 2.0, 1.0], index=idx))
    assert out_sig["days"] == 2 and out_sig["missing"] == 1 and out_sig["trading_days"] == 2
    assert out_sig["mean_pnl"] == pytest.approx(1.0)
    assert out_sig["turnover_per_day"] == pytest.approx(3.0 / 2.0)
    assert out_sig["break_even"] == pytest.approx(2.0 / 3.0)

    # Missing realised observation between two -1 positions: positions [-1, 0, -1] -> turnover [1, 1, 1] = 3
    out_obs = trade_summary(
        pd.Series([-1.0, -1.0, -1.0], index=idx), pd.Series([-1.0, np.nan, -1.0], index=idx)
    )
    assert out_obs["days"] == 2 and out_obs["missing"] == 1 and out_obs["trading_days"] == 2
    assert out_obs["mean_pnl"] == pytest.approx(1.0)
    assert out_obs["turnover_per_day"] == pytest.approx(3.0 / 2.0)
    assert out_obs["break_even"] == pytest.approx(2.0 / 3.0)

    # All missing returns zero days and NaN metrics without raising
    out_empty = trade_summary(
        pd.Series([np.nan, 1.0], index=idx[:2]), pd.Series([1.0, np.nan], index=idx[:2])
    )
    assert out_empty["days"] == 0 and out_empty["missing"] == 2 and pd.isna(out_empty["mean_pnl"])


def test_trade_summary_quantile_threshold_survives_missing_days():
    idx = pd.bdate_range("2022-09-19", periods=6)
    f = pd.Series([1.0, -2.0, 3.0, np.nan, 4.0, 5.0], index=idx)
    realised = pd.Series([1.0, -1.0, 1.0, 1.0, 1.0, 1.0], index=idx)
    # Ex-ante threshold on day 4 uses [1, 2, 3] -> median 2, so 4 trades (+1); day 5 uses [2, 3, 4] -> +1.
    # Full positions: [0, 0, 0, 0, 1, 1] -> turnover [0, 0, 0, 0, 1, 0] = 1 over 5 valid days.
    out = trade_summary(f, realised, quantile=0.5, window=3)
    assert out["days"] == 5 and out["missing"] == 1 and out["trading_days"] == 2
    assert out["turnover_per_day"] == pytest.approx(1.0 / 5.0)
    assert out["break_even"] == pytest.approx(2.0)


def test_break_even_restrict_preserves_calendar_across_missing_days():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "break_even", Path(__file__).resolve().parents[1] / "scripts" / "break_even.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    idx = pd.bdate_range("2022-09-19", periods=3)
    f = pd.Series([1.0, 1.0, 1.0], index=idx)
    r = pd.Series([1.0, np.nan, 1.0], index=idx)
    out = module._restrict(f, r, 0.0, "2022-09-19", "2022-09-21")
    assert out["days"] == 2 and out["missing"] == 1
    assert out["turnover_per_day"] == pytest.approx(3.0 / 2.0)
    assert out["break_even"] == pytest.approx(2.0 / 3.0)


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


def test_sizing_score_uses_previous_values_only():
    from volsurf.economics import sizing_score

    f = pd.Series([1.0, 3.0, 2.0, 4.0, 100.0])
    z = sizing_score(f, window=3)
    assert z.iloc[:3].isna().all()
    # day 3: previous three values 1, 3, 2 -> mean 2, std 1
    assert z.iloc[3] == pytest.approx(2.0)
    # day 4 ignores its own extreme value: previous 3, 2, 4 -> mean 3, std 1
    assert z.iloc[4] == pytest.approx(97.0)


def test_book_pnl_costs_by_hand():
    from volsurf.economics import book_pnl

    index = pd.RangeIndex(3)
    gross = pd.Series([0.1, -0.2, 0.3], index=index)  # long one unit of vega
    w = pd.Series([1.0, 2.0, 0.0], index=index)  # short units
    cost = pd.Series([0.1, 0.1, 0.2], index=index)
    out = book_pnl(gross, w, cost, execution_share=1.0, roll_days=2)
    # gross short: -0.1, 0.4, 0; rebalancing |dw| 1 (from flat), 1, 2 -> 0.1, 0.1, 0.4
    # rolling 2 * w * cost / 2: 0.1, 0.2, 0
    np.testing.assert_allclose(out, [-0.3, 0.1, -0.4])
    np.testing.assert_allclose(book_pnl(gross, w, cost, execution_share=0.0, roll_days=2), [-0.1, 0.4, 0.0])


def test_book_pnl_preserves_alignment_across_missing_gross():
    from volsurf.economics import book_pnl

    index = pd.bdate_range("2023-03-01", periods=3)
    gross = pd.Series([0.1, np.nan, 0.3], index=index)
    w = pd.Series([1.0, 2.0, 1.0], index=index)
    cost = pd.Series([0.1, 0.1, 0.2], index=index)
    out = book_pnl(gross, w, cost, execution_share=1.0, roll_days=2)
    # day 1 is unavailable -> NaN; day 2 rebalances from w[1]=2.0 to w[2]=1.0 (|dw|=1.0, NOT 0)
    assert out.iloc[0] == pytest.approx(-0.3)
    assert pd.isna(out.iloc[1])
    assert out.iloc[2] == pytest.approx(-0.3 - 0.2 * (1.0 + 1.0))
    # mid execution ignores NaN cost on available gross days
    cost_na = pd.Series([np.nan, 0.1, np.nan], index=index)
    mid = book_pnl(gross, w, cost_na, execution_share=0.0, roll_days=2)
    assert mid.iloc[0] == pytest.approx(-0.1)
    assert pd.isna(mid.iloc[1])
    assert mid.iloc[2] == pytest.approx(-0.3)
