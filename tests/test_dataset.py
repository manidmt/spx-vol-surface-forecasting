import numpy as np
import pandas as pd
import pytest

from volsurf import data, dataset
from volsurf.data import HOLDOUT_START, drop_holdout, load_flat_mask, load_surface
from volsurf.dataset import (
    BAD_PRINTS,
    INDICES,
    MONEYNESS,
    PROCESSED,
    TENORS,
    VISIT2,
    apply_bad_prints,
    check_overlap,
    clean,
    detect_bad_prints,
    flat_mask_holdout_path,
    flat_mask_path,
    flat_put_wing,
    flat_wing_mask,
    grid_columns,
    read_smile_csv,
    splice,
    surface_holdout_path,
    surface_path,
)

SPLICE_LAST, SPLICE_FIRST = pd.Timestamp("2018-12-31"), pd.Timestamp("2019-01-02")


def _smooth_surface(n: int = 60, start: str = "2019-01-01") -> pd.DataFrame:
    """A surface with a skewed smile and small common moves, so the detector finds nothing."""
    rng = np.random.default_rng(1)
    index = pd.bdate_range(start, periods=n, name="date")
    smile = np.array([30.0, 24, 21, 20, 19, 18.5, 18, 17.5, 17])
    level = 0.3 * np.cumsum(rng.normal(size=n))
    values = level[:, None, None] + smile[None, None, :] + np.zeros((1, len(TENORS), 1))
    return pd.DataFrame(values.reshape(n, -1), index=index, columns=grid_columns())


def _write_smile(path, tenor: str, with_ticker: bool) -> None:
    names = [f"{m:.1f}" if m not in (80.0, 120.0) else f"{m:.0f}" for m in MONEYNESS]
    frame = pd.DataFrame(
        [[10 + i + j for j in range(9)] for i in range(3)],
        columns=[f"{tenor}_IMPVOL_{n}%MNY_DF" for n in names],
    )
    frame.insert(0, "date", ["2019-01-02", "2019-01-03", "2019-01-04"])
    if with_ticker:
        frame.insert(0, "ticker", "NDX Index")
    frame.to_csv(path, index=False)


@pytest.mark.parametrize("with_ticker", [False, True])
def test_read_smile_csv(tmp_path, with_ticker):
    path = tmp_path / "smile.csv"
    _write_smile(path, "30DAY", with_ticker)
    out = read_smile_csv(path)
    assert list(out.columns) == MONEYNESS
    assert out.index.name == "date"
    assert out.dtypes.unique().tolist() == [np.dtype(float)]
    assert out.iloc[1, 0] == 11 and out.iloc[0, -1] == 18


def test_read_smile_csv_rejects_unsorted_dates(tmp_path):
    path = tmp_path / "smile.csv"
    _write_smile(path, "30DAY", False)
    frame = pd.read_csv(path)
    frame.loc[2, "date"] = "2019-01-02"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="sorted"):
        read_smile_csv(path)


def test_splice_rejects_overlap():
    s = _smooth_surface()
    with pytest.raises(ValueError, match="overlap"):
        splice([s.iloc[:30], s.iloc[29:]])
    assert splice([s.iloc[:30], s.iloc[30:]]).equals(s)


def test_check_overlap_ignores_holdout_rows():
    s = _smooth_surface(n=10, start="2026-10-01")
    other = s.copy()
    other.loc[other.index >= HOLDOUT_START] += 1.0  # differences only inside the hold-out
    assert check_overlap(s, other) == (s.index < HOLDOUT_START).sum()
    other.iloc[0, 0] += 1.0
    with pytest.raises(ValueError, match="differ"):
        check_overlap(s, other)


def test_flat_put_wing_and_clean():
    s = _smooth_surface(start="2022-09-01")  # covers the SPX bad print of 2022-09-20
    s.loc[s.index[3], ("30DAY", 80.0)] = s.loc[s.index[3], ("30DAY", 90.0)]
    s.loc[s.index[4], ("60DAY", 80.0)] = s.loc[s.index[4], ("60DAY", 90.0)]  # other tenor: kept
    flat = flat_put_wing(s)
    assert list(flat[flat].index) == [s.index[3]]
    out = clean(s, "spx")
    assert np.isnan(out.loc[s.index[3], ("30DAY", 80.0)])
    assert out.loc["2022-09-20", "30DAY"].isna().all()
    assert out.isna().sum().sum() == 1 + len(MONEYNESS)


def test_flat_wing_mask_walks_outward():
    s = _smooth_surface(n=5)
    day = s.index[2]
    s.loc[day, ("3MTH", 90.0)] = s.loc[day, ("3MTH", 95.0)]
    s.loc[day, ("3MTH", 80.0)] = s.loc[day, ("3MTH", 90.0)]
    s.loc[day, ("3MTH", 120.0)] = s.loc[day, ("3MTH", 110.0)]
    mask = flat_wing_mask(s)
    assert set(mask.columns[mask.loc[day]]) == {("3MTH", 80.0), ("3MTH", 90.0), ("3MTH", 120.0)}
    assert mask.drop(index=day).to_numpy().sum() == 0
    assert not mask[[(t, 100.0) for t in TENORS]].to_numpy().any()


def test_apply_bad_prints_whole_smile():
    s = _smooth_surface()
    out = apply_bad_prints(s, [(s.index[5].strftime("%Y-%m-%d"), "6MTH")])
    assert out.loc[s.index[5], "6MTH"].isna().all()
    assert out.isna().sum().sum() == len(MONEYNESS)
    assert s.notna().all().all()  # the input is not modified
    with pytest.raises(KeyError):
        apply_bad_prints(s, [("1990-01-01", "6MTH")])


def test_detector_finds_a_spike_but_not_a_common_move():
    s = _smooth_surface()
    assert detect_bad_prints(s).empty
    moved = s.copy()
    moved.iloc[20:] += 8.0  # a real jump shared by every tenor
    assert detect_bad_prints(moved).empty
    spiked = s.copy()
    spiked.loc[s.index[30], ("12MTH", 120.0)] += 40.0
    found = detect_bad_prints(spiked)
    assert (s.index[30], "12MTH", 120.0) in found.index


def test_dataset_main_physically_separates_surface_and_flat_mask(tmp_path, monkeypatch, capsys):
    surface = _smooth_surface(n=10, start="2026-10-01")  # spans HOLDOUT_START (2026-10-08)
    mask = pd.DataFrame(False, index=surface.index, columns=surface.columns)
    mask.loc[pd.Timestamp("2026-10-06"), ("60DAY", 80.0)] = True
    mask.loc[pd.Timestamp("2026-10-09"), ("60DAY", 80.0)] = True

    monkeypatch.setattr(dataset, "PROCESSED", tmp_path)
    monkeypatch.setitem(data.SURFACES, "spx_v2", tmp_path / "surface_v2_spx.pkl")
    monkeypatch.setattr(dataset, "build", lambda index: (surface, mask))

    dataset.main(["--indices", "spx"])
    out = capsys.readouterr().out
    assert "2026-10-07" in out
    assert "2026-10-08" not in out and "2026-10-09" not in out

    s_primary, s_holdout = surface_path("spx"), surface_holdout_path("spx")
    m_primary, m_holdout = flat_mask_path("spx"), flat_mask_holdout_path("spx")
    for p in (s_primary, s_holdout, m_primary, m_holdout):
        assert p.exists()

    assert (pd.read_pickle(s_primary).index < HOLDOUT_START).all()
    assert (pd.read_pickle(s_holdout).index >= HOLDOUT_START).all()
    assert (pd.read_pickle(m_primary).index < HOLDOUT_START).all()
    assert (pd.read_pickle(m_holdout).index >= HOLDOUT_START).all()

    pd.testing.assert_frame_equal(load_surface(s_primary), drop_holdout(surface))
    pd.testing.assert_frame_equal(load_surface(s_primary, include_holdout=True), surface)
    pd.testing.assert_frame_equal(load_flat_mask(m_primary), drop_holdout(mask))
    pd.testing.assert_frame_equal(load_flat_mask(m_primary, include_holdout=True), mask)

    # Rebuilding without hold-out rows removes stale sidecars for both surface and flat mask.
    monkeypatch.setattr(dataset, "build", lambda index: (drop_holdout(surface), drop_holdout(mask)))
    dataset.main(["--indices", "spx"])
    assert s_primary.exists() and m_primary.exists()
    assert not s_holdout.exists() and not m_holdout.exists()


# --- real data -------------------------------------------------------------------------------


def _load(index: str, include_holdout: bool = False) -> pd.DataFrame:
    path = surface_path(index)
    if not path.exists():
        pytest.skip(f"{path} not available (run python -m volsurf.dataset)")
    return load_surface(path, include_holdout=include_holdout)


@pytest.mark.slow
@pytest.mark.parametrize("index", INDICES)
def test_v2_format(index):
    s = _load(index)
    assert s.columns.equals(grid_columns())
    assert s.index.name == "date"
    assert s.index.is_monotonic_increasing and s.index.is_unique
    assert s.dtypes.unique().tolist() == [np.dtype(float)]
    assert s.index[0] == pd.Timestamp("2005-01-03")
    assert s.index[-1] == pd.Timestamp("2026-10-07")
    assert len(s) == 5475
    flat = load_flat_mask(flat_mask_path(index))
    assert flat.index.equals(s.index) and flat.columns.equals(s.columns)
    assert flat.index.max() < HOLDOUT_START
    assert not (flat & s.isna()).to_numpy().any()  # the mask only covers points left in the surface


@pytest.mark.slow
@pytest.mark.parametrize("index", INDICES)
def test_v2_holdout_is_sealed(index):
    if not surface_path(index).exists():
        pytest.skip(f"{surface_path(index)} not available")
    primary = pd.read_pickle(surface_path(index))
    primary_flat = pd.read_pickle(flat_mask_path(index))
    assert (primary.index < HOLDOUT_START).all()
    assert (primary_flat.index < HOLDOUT_START).all()

    holdout_surf = pd.read_pickle(surface_holdout_path(index))
    holdout_flat = pd.read_pickle(flat_mask_holdout_path(index))
    assert len(holdout_surf) > 0 and (holdout_surf.index >= HOLDOUT_START).all()
    assert holdout_flat.index.equals(holdout_surf.index)

    assert _load(index).index.max() < HOLDOUT_START
    assert _load(index, include_holdout=True).index.max() >= HOLDOUT_START
    assert load_flat_mask(flat_mask_path(index)).index.max() < HOLDOUT_START
    assert load_flat_mask(flat_mask_path(index), include_holdout=True).index.max() >= HOLDOUT_START


@pytest.mark.slow
@pytest.mark.parametrize("index", INDICES)
def test_v2_cleaning(index):
    s = _load(index)
    assert not flat_put_wing(s).any()
    for date, tenor in BAD_PRINTS[index]:
        assert s.loc[date, tenor].isna().all()
    assert detect_bad_prints(s).empty


@pytest.mark.slow
def test_spx_v2_matches_first_dataset_from_2019():
    first = PROCESSED / "surface_clean.pkl"
    if not first.exists():
        pytest.skip(f"{first} not available")
    v1, v2 = load_surface(first), _load("spx")
    pd.testing.assert_frame_equal(v2.loc[v2.index >= SPLICE_FIRST], v1, check_freq=False)


@pytest.mark.slow
def test_spx_v2_flat_wing_days():
    s, flat_days = _load("spx"), 334  # 223 in 2005, 80 in 2013, 31 in 2014
    gone = s[("30DAY", 80.0)].isna() & s[("30DAY", 90.0)].notna()
    assert gone.sum() == flat_days
    assert set(gone[gone].index.year) == {2005, 2013, 2014}


@pytest.mark.slow
@pytest.mark.parametrize("index", INDICES)
def test_v2_continuity_at_2018_2019(index):
    s = _load(index)
    assert s.index.get_loc(SPLICE_FIRST) == s.index.get_loc(SPLICE_LAST) + 1  # no lost days
    for day in (SPLICE_LAST, SPLICE_FIRST):  # the short tenors are complete on both sides
        assert s.loc[day, ["30DAY", "60DAY", "3MTH"]].notna().all()
    # the move across the join is an ordinary daily move, not a level shift between sources
    _assert_ordinary_move(s.diff().abs(), SPLICE_FIRST, 0.995)
    assert s.diff().abs().mean(axis=1)[SPLICE_FIRST] < s.diff().abs().mean(axis=1).quantile(0.95)
    # nor a change in the shape of the smile: the skew (90 % minus 110 %) moves like on any other day
    skew = s.xs(90.0, axis=1, level="moneyness") - s.xs(110.0, axis=1, level="moneyness")
    _assert_ordinary_move(skew.diff().abs(), SPLICE_FIRST, 0.99)


def _assert_ordinary_move(change: pd.DataFrame, day: pd.Timestamp, quantile: float) -> None:
    """Every finite absolute change on ``day`` is below its column's ``quantile`` over the sample."""
    on_day = change.loc[day].dropna()
    assert len(on_day) > 0
    assert (on_day < change.quantile(quantile)[on_day.index]).all()


def _read_reduced(path) -> pd.DataFrame:
    """A reduced-grid CSV (any subset of the moneyness), dates x moneyness."""
    raw = pd.read_csv(path).drop(columns="ticker")
    index = pd.DatetimeIndex(pd.to_datetime(raw.pop("date")), name="date")
    moneyness = raw.columns.str.extract(r"IMPVOL_([\d.]+)%", expand=False).astype(float)
    return pd.DataFrame(raw.to_numpy(dtype=float), index=index, columns=moneyness)


@pytest.mark.slow
@pytest.mark.parametrize("index", ["ndx", "rut"])
def test_v2_matches_reduced_grids_of_first_batch(index):
    """From 2019 the full grids equal the reduced 30D/3M/12M x 90-110 % grids of the first batch."""
    s = _load(index)
    for tenor in ("30DAY", "3MTH", "12MTH"):
        reduced = drop_holdout(_read_reduced(VISIT2 / f"P2_{index.upper()}_{tenor}.csv"))
        full = s.loc[reduced.index, tenor][reduced.columns]
        raw_like = full.where(full.notna(), reduced)  # cleaned points may be NaN in the v2 grid
        np.testing.assert_array_equal(raw_like.to_numpy(), reduced.to_numpy())
