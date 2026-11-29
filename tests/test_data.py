import pandas as pd
import pytest

from volsurf.data import drop_holdout, grid_shape, load_surface


def _frame() -> pd.DataFrame:
    index = pd.to_datetime(["2026-10-07", "2026-10-08"])
    return pd.DataFrame({"a": [1.0, 2.0]}, index=index)


def test_drop_holdout_default():
    out = drop_holdout(_frame())
    assert list(out.index) == [pd.Timestamp("2026-10-07")]
    assert len(drop_holdout(_frame(), include_holdout=True)) == 2


def test_grid_shape(synthetic_surface):
    assert grid_shape(synthetic_surface) == (7, 9)


@pytest.mark.slow
def test_load_surface_real(real_surface):
    df = load_surface()
    assert df.shape == (1952, 63)
    assert df.index[0] == pd.Timestamp("2019-01-02")
    assert df.index[-1] == pd.Timestamp("2026-10-07")
    assert list(df.columns.names) == ["tenor", "moneyness"]
    expected = ["30DAY", "60DAY", "3MTH", "6MTH", "12MTH", "18MTH", "24MTH"]
    assert list(df.columns.get_level_values("tenor").unique()) == expected


def test_surface_registry():
    from volsurf.data import DEFAULT_SURFACE, SURFACE_PATH, SURFACES, flat_mask_file, surface_file

    assert surface_file(DEFAULT_SURFACE) == SURFACE_PATH
    assert flat_mask_file("spx_v2") == SURFACES["spx_v2"].with_name("surface_v2_spx_flat.pkl")
    with pytest.raises(ValueError, match="unknown surface"):
        surface_file("vix")
    with pytest.raises(ValueError, match="no flat-wing mask"):
        flat_mask_file("spx_v1")


def test_flat_days_covers_the_day_after(tmp_path, monkeypatch):
    from volsurf import data

    index = pd.bdate_range("2020-01-01", periods=6)
    mask = pd.DataFrame(False, index=index, columns=["a", "b"])
    mask.iloc[2, 1] = True
    monkeypatch.setitem(data.SURFACES, "toy_v2", tmp_path / "toy.pkl")
    mask.to_pickle(tmp_path / "toy_flat.pkl")
    assert list(data.flat_days("toy_v2", index)) == list(index[[2, 3]])
    assert list(data.flat_days("toy_v2", index[3:])) == [index[3]]  # day 2 is before the window
