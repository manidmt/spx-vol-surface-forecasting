import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from volsurf.combine import combination_weights, combine_forecasts

COLS = pd.MultiIndex.from_tuples([("30DAY", 90.0), ("30DAY", 100.0)], names=["tenor", "moneyness"])
DAYS = pd.bdate_range("2020-01-01", "2020-03-31")  # refits: 2020-01-01, 2020-02-03, 2020-03-02
JAN, FEB, MAR = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-03"), pd.Timestamp("2020-03-02")
C90, C100 = ("30DAY", 90.0), ("30DAY", 100.0)


def const(value: float) -> pd.DataFrame:
    return pd.DataFrame(float(value), index=DAYS, columns=COLS)


@pytest.fixture
def setup():
    # |error|: reference 1, a 0.5, b 0.75, c 2.0 -> skills 0.5, 0.25, -1
    return const(0.0), {"a": const(0.5), "b": const(0.75), "c": const(2.0)}, const(1.0)


def w(weights: pd.DataFrame, refit: pd.Timestamp, member: str, cell: tuple = C90) -> float:
    return float(weights.loc[refit, (member, *cell)])


def test_equal_scheme_is_uniform(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "equal")
    assert list(weights.index) == [JAN, FEB, MAR]
    assert weights.index.name == "refit"
    assert list(weights.columns.names) == ["member", "tenor", "moneyness"]
    assert list(weights.columns.get_level_values("member").unique()) == ["a", "b", "c"]
    assert np.allclose(weights.to_numpy(), 1 / 3)


def test_skill_weights_are_positive_skill_shares(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "skill", window=10, min_history=10)
    for refit in [FEB, MAR]:
        for cell in [C90, C100]:
            assert w(weights, refit, "a", cell) == pytest.approx(2 / 3)
            assert w(weights, refit, "b", cell) == pytest.approx(1 / 3)
            assert w(weights, refit, "c", cell) == 0.0
    assert np.allclose(weights.loc[JAN].to_numpy(), 1 / 3)


def test_burn_in_until_min_history(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "skill", window=30, min_history=30)
    assert np.allclose(weights.loc[FEB].to_numpy(), 1 / 3)  # 23 January days < 30
    assert w(weights, MAR, "a") == pytest.approx(2 / 3)


def test_nonpositive_skills_fall_back_to_equal(setup):
    actual, _, reference = setup
    members = {"a": const(2.0), "b": const(3.0)}
    weights = combination_weights(actual, members, reference, "skill", window=10, min_history=10)
    assert np.allclose(weights.loc[FEB].to_numpy(), 1 / 2)


def test_winner_takes_lowest_mae_first_on_ties(setup):
    actual, _, reference = setup
    members = {"a": const(0.5), "b": const(0.5), "c": const(0.75)}
    weights = combination_weights(actual, members, reference, "winner", window=10, min_history=10)
    assert (w(weights, FEB, "a"), w(weights, FEB, "b"), w(weights, FEB, "c")) == (1.0, 0.0, 0.0)


def test_weights_ignore_data_from_refit_date_on(setup):
    actual, members, reference = setup
    base = combination_weights(actual, members, reference, "skill", window=10, min_history=10)
    actual2, members2 = actual.copy(), {k: v.copy() for k, v in members.items()}
    actual2.loc[FEB:] = 7.0
    members2["c"].loc[FEB:] = 0.0
    moved = combination_weights(actual2, members2, reference, "skill", window=10, min_history=10)
    assert_series_equal(moved.loc[JAN], base.loc[JAN])
    assert_series_equal(moved.loc[FEB], base.loc[FEB])
    assert not np.allclose(moved.loc[MAR].to_numpy(), base.loc[MAR].to_numpy())


def test_window_keeps_last_valid_days(setup):
    actual, members, reference = setup
    members["a"] = const(5.0)
    members["a"].loc["2020-02-24":"2020-02-28"] = 0.0
    weights = combination_weights(actual, members, reference, "skill", window=5, min_history=5)
    assert w(weights, MAR, "a") == pytest.approx(0.8)
    assert w(weights, MAR, "b") == pytest.approx(0.2)
    assert w(weights, MAR, "c") == 0.0


def test_history_skips_days_with_any_nan(setup):
    actual, members, reference = setup
    members["a"].loc["2020-02-21"] = 3.0
    actual.loc["2020-02-28", C90] = np.nan
    weights = combination_weights(actual, members, reference, "skill", window=5, min_history=5)
    drop = pd.Timestamp("2020-02-28")
    dropped = combination_weights(
        actual.drop(drop),
        {k: v.drop(drop) for k, v in members.items()},
        reference.drop(drop),
        "skill",
        window=5,
        min_history=5,
    )
    assert_series_equal(weights.loc[MAR], dropped.loc[MAR])
    assert w(weights, MAR, "a") < 2 / 3  # the 3.0 day on 2020-02-21 is inside the window


def test_skill_cell_weights_follow_each_cell(setup):
    actual, _, reference = setup
    a, b = const(0.5), const(2.0)
    a[C100], b[C100] = 2.0, 0.5
    weights = combination_weights(
        actual, {"a": a, "b": b}, reference, "skill_cell", window=10, min_history=10
    )
    assert (w(weights, FEB, "a", C90), w(weights, FEB, "b", C90)) == (1.0, 0.0)
    assert (w(weights, FEB, "a", C100), w(weights, FEB, "b", C100)) == (0.0, 1.0)


def test_skill_cell_counts_valid_days_per_cell(setup):
    actual, _, reference = setup
    a, b = const(0.5), const(0.75)
    b.loc["2020-02-28"] = 0.0
    actual.loc["2020-02-28", C90] = np.nan
    weights = combination_weights(actual, {"a": a, "b": b}, reference, "skill_cell", window=1, min_history=1)
    assert w(weights, MAR, "b", C100) == pytest.approx(2 / 3)
    assert w(weights, MAR, "a", C100) == pytest.approx(1 / 3)
    assert w(weights, MAR, "a", C90) == pytest.approx(2 / 3)
    assert w(weights, MAR, "b", C90) == pytest.approx(1 / 3)


def test_bad_arguments_raise(setup):
    actual, members, reference = setup
    with pytest.raises(ValueError, match="scheme"):
        combination_weights(actual, members, reference, "median")
    with pytest.raises(ValueError, match="window"):
        combination_weights(actual, members, reference, "skill", window=0, min_history=0)
    with pytest.raises(ValueError, match="min_history"):
        combination_weights(actual, members, reference, "skill", window=252, min_history=300)
    with pytest.raises(ValueError, match="'b'"):
        combination_weights(actual, {**members, "b": members["b"].iloc[:-1]}, reference, "skill")
    with pytest.raises(ValueError, match="'c'"):
        combination_weights(actual, {**members, "c": members["c"][[C100, C90]]}, reference, "skill")
    with pytest.raises(ValueError, match="actual"):
        combination_weights(actual.iloc[1:], members, reference, "skill")
    with pytest.raises(ValueError, match="member"):
        combination_weights(actual, {}, reference, "skill")


def test_combine_applies_each_refit_weights_to_its_month(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "skill", window=10, min_history=10)
    combined = combine_forecasts(members, weights)
    assert combined.index.equals(DAYS) and combined.columns.equals(COLS)
    assert np.allclose(combined.loc["2020-01"].to_numpy(), (0.5 + 0.75 + 2.0) / 3)
    assert np.allclose(combined.loc["2020-02"].to_numpy(), 2 / 3 * 0.5 + 1 / 3 * 0.75)


def test_combine_propagates_member_nan(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "skill", window=10, min_history=10)
    members["c"].loc["2020-02-10", C90] = np.nan  # c has weight 0 in February
    combined = combine_forecasts(members, weights)
    assert np.isnan(combined.loc["2020-02-10", C90])
    assert np.isfinite(combined.loc["2020-02-10", C100])


def test_combine_rejects_other_members(setup):
    actual, members, reference = setup
    weights = combination_weights(actual, members, reference, "equal")
    with pytest.raises(ValueError, match="members"):
        combine_forecasts({"a": members["a"], "b": members["b"]}, weights)
