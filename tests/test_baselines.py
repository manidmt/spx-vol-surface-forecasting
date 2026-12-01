import numpy as np
import pandas as pd
import pytest
from leakage import assert_no_leakage, leakage_dates

from volsurf.models.baselines import AR1Huber, Persistence
from volsurf.protocol import walk_forward

PREDS_PATH = "data/processed/surface_preds.pkl"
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
