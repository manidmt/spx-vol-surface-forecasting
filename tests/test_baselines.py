from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from leakage import assert_no_leakage, leakage_dates

from volsurf import evaluate, run
from volsurf.io import load_run
from volsurf.models import KINDS, build_model
from volsurf.models.baselines import (
    TENOR_DAYS,
    AR1Huber,
    ForwardVarianceRollDown,
    Persistence,
    TotalVarianceRollDown,
)
from volsurf.protocol import walk_forward

PREDS_PATH = "data/processed/surface_preds.pkl"
CONFIGS_LONG = Path(__file__).resolve().parents[1] / "configs" / "long"
TEST_START = pd.Timestamp("2020-01-01")


@pytest.mark.slow
def test_persistence_matches_notebook(real_surface):
    ref = pd.read_pickle(PREDS_PATH)["persistence"]
    out = walk_forward(Persistence(), real_surface)
    pd.testing.assert_frame_equal(out, ref, check_freq=False)


@pytest.mark.slow
def test_ar1_matches_notebook(real_surface):
    ref = pd.read_pickle(PREDS_PATH)["ar1_rolling252_huber"]
    out = walk_forward(AR1Huber(252), real_surface)
    pd.testing.assert_frame_equal(out, ref, check_freq=False, atol=1e-8, rtol=0)


def test_persistence_no_leakage(synthetic_surface):
    dates = [*leakage_dates(synthetic_surface, TEST_START), synthetic_surface.index[449]]
    assert_no_leakage(Persistence, synthetic_surface, TEST_START, dates)


def test_ar1_no_leakage(synthetic_surface):
    surface = synthetic_surface.loc[:"2020-04-30"]  # three refits are enough and keep the test fast
    assert_no_leakage(lambda: AR1Huber(252), surface, TEST_START, leakage_dates(surface, TEST_START))


def test_ar1_survives_nan_row(synthetic_surface):
    out = walk_forward(AR1Huber(252), synthetic_surface, TEST_START)
    # a NaN row at t-1 or t-2 makes the forecast undefined (level or last change is NaN)
    undefined = out.index.isin(synthetic_surface.index[[401, 402]])
    assert out[~undefined].notna().all().all()
    assert out[undefined].isna().all().all()


def test_ar1_names():
    assert AR1Huber(252).name == "ar1_rolling252_huber"
    assert AR1Huber(100).name == "ar1_rolling100_huber"
    assert AR1Huber(None).name == "ar1_expanding_huber"


@pytest.mark.parametrize("step", [1.0, -1.0, 0.1, -0.1, 0.0])
def test_ar1_constant_change_positive_negative_and_zero(step):
    dates = pd.bdate_range("2021-01-01", periods=15)
    history = pd.DataFrame({"IV": 20.0 + step * np.arange(len(dates))}, index=dates)
    model = AR1Huber()
    model.fit(history)
    assert model.params[0, 0] == pytest.approx(step)
    assert model.params[0, 1] == pytest.approx(0.0)
    assert model.predict_change(history)[0] == pytest.approx(step)


def test_ar1_constant_regressor_with_varying_target():
    dates = pd.bdate_range("2021-01-01", periods=12)
    # Build changes so lagged x is constant (+1.0) on all valid pairs while y has a terminal jump.
    levels = 20.0 + np.arange(len(dates), dtype=float)
    levels[-1] += 5.0  # last change is +6.0 while all prior changes (all x values in pairs) are +1.0
    history = pd.DataFrame({"IV": levels}, index=dates)
    model = AR1Huber()
    model.fit(history)
    assert model.params[0, 0] == pytest.approx(1.0)
    assert model.params[0, 1] == pytest.approx(0.0)
    assert model.predict_change(history)[0] == pytest.approx(1.0)


def _tenor_grid(levels_by_tenor: dict[str, list[float]], dates: pd.DatetimeIndex) -> pd.DataFrame:
    tenors = list(levels_by_tenor)
    moneyness = [90.0, 100.0, 110.0]
    cols = pd.MultiIndex.from_product([tenors, moneyness], names=["tenor", "moneyness"])
    row = np.concatenate([np.asarray(levels_by_tenor[t], dtype=float) for t in tenors])
    data = np.tile(row, (len(dates), 1))
    return pd.DataFrame(data, index=dates, columns=cols)


def test_rolldown_flat_term_structure_is_zero_change():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    levels = {t: [24.0, 20.0, 18.0] for t in TENOR_DAYS}
    surface = _tenor_grid(levels, dates)
    for model in (TotalVarianceRollDown(), ForwardVarianceRollDown()):
        out = walk_forward(model, surface, test_start=pd.Timestamp("2020-01-03"))
        pd.testing.assert_frame_equal(out, surface.shift(1).loc[out.index])


def test_rolldown_formulas_across_weekday_weekend_and_holiday_gaps():
    # Thu -> Fri (h=1), Fri -> Mon (h=3), Mon -> Fri (h=4, holiday-like gap)
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-10"])
    base = {
        "30DAY": [22.0, 16.0, 14.0],
        "60DAY": [23.0, 18.0, 15.0],
        "3MTH": [23.5, 19.0, 16.0],
        "6MTH": [24.0, 20.0, 17.5],
        "12MTH": [24.5, 21.0, 19.0],
        "18MTH": [25.0, 21.5, 19.5],
        "24MTH": [25.5, 22.0, 20.0],
    }
    surface = _tenor_grid(base, dates)
    tenors = list(TENOR_DAYS)
    maturities = np.array([TENOR_DAYS[t] for t in tenors], dtype=float)

    out_tv = walk_forward(TotalVarianceRollDown(), surface, test_start=pd.Timestamp("2020-01-03"))
    out_fv = walk_forward(ForwardVarianceRollDown(), surface, test_start=pd.Timestamp("2020-01-03"))

    gaps = [1.0, 3.0, 4.0]
    for row_idx, (day, h) in enumerate(zip(out_tv.index, gaps, strict=True)):
        prev = surface.iloc[row_idx]
        for j, t in enumerate(tenors):
            for m in (90.0, 100.0, 110.0):
                s0 = prev[(t, m)]
                w0 = s0**2 * maturities[j]
                if j < len(tenors) - 1:
                    s1 = prev[(tenors[j + 1], m)]
                    w1 = s1**2 * maturities[j + 1]
                    deriv = (w1 - w0) / (maturities[j + 1] - maturities[j])
                    expected_tv = np.sqrt((w0 + deriv * h) / (maturities[j] + h))
                else:
                    deriv = s0**2
                    expected_tv = s0  # flat IV extension at 24MTH
                short_var = prev[("30DAY", m)] ** 2
                expected_fv = np.sqrt(max(w0 + (deriv - short_var) * h, 0.0) / maturities[j])
                assert out_tv.loc[day, (t, m)] == pytest.approx(expected_tv, abs=1e-12)
                assert out_fv.loc[day, (t, m)] == pytest.approx(expected_fv, abs=1e-12)
        # 24MTH: flat IV extension gives 0 change for TV roll-down, non-zero for forward-variance roll-down
        assert out_tv.loc[day, ("24MTH", 100.0)] == pytest.approx(prev[("24MTH", 100.0)], abs=1e-12)
        assert out_fv.loc[day, ("24MTH", 100.0)] > prev[("24MTH", 100.0)]


def test_rolldown_forward_variance_floors_severe_inversion_and_preserves_nans():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-06"])  # h = 4 days
    # Severe inversion at 30DAY->60DAY so W_30 + (dW - sigma_30^2)*h < 0 at m=90
    levels = {
        "30DAY": [80.0, np.nan, 18.0],
        "60DAY": [20.0, 20.0, np.nan],
        "24MTH": [20.0, 20.0, 20.0],
    }
    surface = _tenor_grid(levels, dates)
    tv_change = TotalVarianceRollDown().predict_change(
        surface.iloc[:1], forecast_date=pd.Timestamp("2020-01-06")
    )
    fv_change = ForwardVarianceRollDown().predict_change(
        surface.iloc[:1], forecast_date=pd.Timestamp("2020-01-06")
    )
    tv_pred = pd.Series(surface.iloc[0].to_numpy() + tv_change, index=surface.columns)
    fv_pred = pd.Series(surface.iloc[0].to_numpy() + fv_change, index=surface.columns)

    # At m=90: 30DAY W = 6400*30 = 192000, 60DAY W = 400*60 = 24000 => dW = -5600,
    # W_fwd = 192000 + (-5600 - 6400)*4 = 144000 > 0; check with larger gap h=20 to hit the 0 floor
    fv_floor_change = ForwardVarianceRollDown().predict_change(
        surface.iloc[:1], forecast_date=pd.Timestamp("2020-01-22")
    )
    fv_floor_pred = pd.Series(surface.iloc[0].to_numpy() + fv_floor_change, index=surface.columns)
    assert fv_floor_pred[("30DAY", 90.0)] == pytest.approx(0.0)

    # NaN propagation: m=100 has 30DAY NaN -> all tenors NaN for FV; only 30DAY NaN for TV
    assert np.isnan(tv_pred[("30DAY", 100.0)])
    assert np.isfinite(tv_pred[("60DAY", 100.0)])
    assert fv_pred.xs(100.0, level="moneyness").isna().all()
    # m=110 has 60DAY NaN -> 30DAY and 60DAY NaN for both, 24MTH still finite
    assert np.isnan(tv_pred[("30DAY", 110.0)]) and np.isnan(fv_pred[("30DAY", 110.0)])
    assert np.isfinite(tv_pred[("24MTH", 110.0)]) and np.isfinite(fv_pred[("24MTH", 110.0)])


def test_rolldown_column_order_invariance_and_validation():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    levels = {t: [20.0 + i, 18.0 + i, 16.0 + i] for i, t in enumerate(TENOR_DAYS)}
    surface = _tenor_grid(levels, dates)
    shuffled = surface[surface.columns[::-1]]
    for cls in (TotalVarianceRollDown, ForwardVarianceRollDown):
        base = walk_forward(cls(), surface, test_start=pd.Timestamp("2020-01-03"))
        rev = walk_forward(cls(), shuffled, test_start=pd.Timestamp("2020-01-03"))
        pd.testing.assert_frame_equal(rev[surface.columns], base)
        with pytest.raises(ValueError, match="strictly after"):
            cls().predict_change(surface.iloc[:1], forecast_date=pd.Timestamp("2020-01-02"))
        bad_cols = pd.DataFrame([[1.0]], index=dates[:1], columns=["a"])
        with pytest.raises(ValueError, match="MultiIndex"):
            cls().predict_change(bad_cols, forecast_date=pd.Timestamp("2020-01-03"))
        bad_tenor = pd.DataFrame(
            [[20.0]],
            index=dates[:1],
            columns=pd.MultiIndex.from_tuples([("9MTH", 100.0)], names=["tenor", "moneyness"]),
        )
        with pytest.raises(ValueError, match="unknown tenor"):
            cls().predict_change(bad_tenor, forecast_date=pd.Timestamp("2020-01-03"))


@pytest.mark.parametrize("cls", [TotalVarianceRollDown, ForwardVarianceRollDown])
def test_rolldown_no_leakage(synthetic_surface, cls):
    surface = synthetic_surface.loc[:"2020-04-30"]
    dates = [*leakage_dates(surface, TEST_START), surface.index[-1]]
    assert_no_leakage(cls, surface, TEST_START, dates)


@pytest.mark.parametrize(
    "kind,cfg_name,expected_cls",
    [
        ("rolldown_total_var", "rolldown_total_var.toml", TotalVarianceRollDown),
        ("rolldown_forward_var", "rolldown_forward_var.toml", ForwardVarianceRollDown),
    ],
)
def test_rolldown_registry_configs_and_cli_entry_points(
    tmp_path, monkeypatch, synthetic_surface, kind, cfg_name, expected_cls
):
    assert kind in KINDS
    model = build_model(kind, f"{kind}_custom", {})
    assert isinstance(model, expected_cls)
    assert model.name == f"{kind}_custom"
    with pytest.raises(ValueError, match="takes no params"):
        build_model(kind, kind, {"window": 10})

    cfg_path = CONFIGS_LONG / cfg_name
    assert cfg_path.exists()
    cfg_text = cfg_path.read_text()
    assert f'kind = "{kind}"' in cfg_text
    assert 'surface = "spx_v2"' in cfg_text
    assert 'test_start = "2008-01-01"' in cfg_text

    # Run through normal CLI entry points (run.main + evaluate.main) on synthetic surface
    surface = synthetic_surface.copy()
    surface.index = pd.bdate_range("2007-06-01", periods=len(surface), name="date")
    monkeypatch.setattr(run, "load_surface", lambda *args, **kwargs: surface)
    monkeypatch.setattr(evaluate, "load_surface", lambda *args, **kwargs: surface)

    runs_dir = tmp_path / "runs"
    rw_dir = run.main([str(CONFIGS_LONG / "persistence.toml"), "--runs-dir", str(runs_dir)])
    rd_dir = run.main([str(cfg_path), "--runs-dir", str(runs_dir)])

    preds, meta = load_run(rd_dir)
    assert meta["surface"] == "spx_v2"
    assert meta["include_holdout"] is False
    expected = walk_forward(expected_cls(), surface, pd.Timestamp("2008-01-01"))
    pd.testing.assert_frame_equal(preds, expected, check_freq=False)

    out = evaluate.main([str(rw_dir), str(rd_dir), "--surface", "spx_v2", "--reference", "persistence_long"])
    assert f"{kind}_long" in out["summary"].index
