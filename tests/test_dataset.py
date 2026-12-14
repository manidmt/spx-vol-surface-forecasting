import numpy as np
import openpyxl
import pandas as pd
import pytest

from volsurf import data, dataset
from volsurf.data import HOLDOUT_START, drop_holdout, load_flat_mask, load_surface
from volsurf.dataset import (
    BAD_PRINTS,
    EU_INDICES,
    INDICES,
    MONEYNESS,
    PROCESSED,
    TENORS,
    US_INDICES,
    VISIT2,
    apply_bad_prints,
    check_overlap,
    clean,
    degenerate_smiles,
    detect_bad_prints,
    flat_mask_holdout_path,
    flat_mask_path,
    flat_put_wing,
    flat_wing_mask,
    grid_columns,
    raw_grid,
    read_smile_csv,
    read_xlsx_grid,
    splice,
    surface_holdout_path,
    surface_path,
    suspect_days,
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
@pytest.mark.parametrize("index", US_INDICES)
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
@pytest.mark.parametrize("index", US_INDICES)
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
@pytest.mark.parametrize("index", US_INDICES)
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


# --- European surfaces (third visit, Excel bands) ----------------------------------------------


def _write_band_book(path, sheet, ticker, bands) -> None:
    """``bands``: list of (label, fields, rows); a row is (date, *values) or a single error string."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    col = 1
    for label, fields, rows in bands:
        ws.cell(1, col, label)
        ws.cell(2, col, ticker)
        for k, field in enumerate(fields):
            ws.cell(2, col + 1 + k, field)
        for i, row in enumerate(rows):
            for k, value in enumerate(row):
                ws.cell(3 + i, col + k, value)
        col += len(fields) + 3
    wb.save(path)


def _fields(tenor: str) -> list[str]:
    names = [f"{m:.1f}" if m not in (80.0, 120.0) else f"{m:.0f}" for m in MONEYNESS]
    return [f"{tenor}_IMPVOL_{n}%MNY_DF" for n in names]


def _band_rows(days, level: float, missing_wings: bool = False) -> list[tuple]:
    rows = []
    for i, day in enumerate(days):
        values = [level + i + 0.1 * j for j in range(9)]
        if missing_wings:
            values[0] = values[-1] = None
        rows.append((day.to_pydatetime(), *values))
    return rows


def _write_eu_books(root, error_band: bool = True) -> list[tuple[str, str]]:
    """One workbook per tenor; the 12MTH sheet has an error band replaced by a second workbook."""
    early, late = pd.bdate_range("2019-01-01", periods=3), pd.bdate_range("2019-01-04", periods=3)
    sources = []
    for t_i, tenor in enumerate(TENORS):
        bands = [("late", _fields(tenor), _band_rows(late, 20 + t_i))]
        if tenor == "12MTH" and error_band:
            bands.append(("early", _fields(tenor), [("#N/A Invalid Parameter",)]))
            _write_band_book(
                root / "fix.xlsx",
                "fix",
                "DAX Index",
                [("early", _fields(tenor), _band_rows(early, 20 + t_i - 3, missing_wings=True))],
            )
        else:
            bands.append(("early", _fields(tenor), _band_rows(early, 20 + t_i - 3, missing_wings=True)))
        _write_band_book(root / f"{tenor}.xlsx", tenor, "DAX Index", bands)
        sources.append((f"{tenor}.xlsx", tenor))
    if error_band:
        sources.append(("fix.xlsx", "fix"))
    return sources


def test_read_xlsx_grid_assembles_bands_and_sources(tmp_path):
    sources = _write_eu_books(tmp_path)
    grid = read_xlsx_grid(sources, "DAX Index", {("12MTH.xlsx", "12MTH", "early")}, root=tmp_path)
    assert grid.columns.equals(grid_columns())
    assert list(grid.index) == list(pd.bdate_range("2019-01-01", periods=6))
    assert grid.index.name == "date"
    # the early band lacks the wings: NaN, never filled from anywhere else
    assert grid.loc[:"2019-01-03", (slice(None), 80.0)].isna().all().all()
    assert grid.loc["2019-01-04":].notna().all().all()
    assert grid.loc["2019-01-02", ("12MTH", 90.0)] == pytest.approx(20 + 4 - 3 + 1 + 0.1)


def test_read_xlsx_grid_rejects_unexpected_error_band_or_ticker(tmp_path):
    sources = _write_eu_books(tmp_path)
    with pytest.raises(ValueError, match="error bands"):
        read_xlsx_grid(sources, "DAX Index", set(), root=tmp_path)
    with pytest.raises(ValueError, match="ticker"):
        read_xlsx_grid(sources, "SX5E Index", {("12MTH.xlsx", "12MTH", "early")}, root=tmp_path)


def test_read_xlsx_grid_rejects_conflicting_overlap(tmp_path):
    sources = _write_eu_books(tmp_path, error_band=False)
    day = pd.bdate_range("2019-01-04", periods=1)
    _write_band_book(
        tmp_path / "clash.xlsx", "c", "DAX Index", [("x", _fields("30DAY"), _band_rows(day, 99.0))]
    )
    with pytest.raises(ValueError, match="disagree"):
        read_xlsx_grid([*sources, ("clash.xlsx", "c")], "DAX Index", set(), root=tmp_path)


def test_degenerate_smiles_and_suspect_days():
    s = _smooth_surface()
    assert not suspect_days(s).any()
    flat = s.copy()
    flat.loc[s.index[10], "24MTH"] = 17.0  # a constant smile below the detector threshold
    assert degenerate_smiles(flat).loc[s.index[10], "24MTH"]
    assert detect_bad_prints(flat).empty
    assert suspect_days(flat)[s.index[10]]
    spiked = s.copy()
    spiked.loc[s.index[30], ("60DAY", 120.0)] += 8.0  # below the detector threshold, above the suspect one
    assert detect_bad_prints(spiked).empty
    assert suspect_days(spiked)[s.index[30]]


EU_FIRST = {"sx5e": pd.Timestamp("2006-01-02"), "dax": pd.Timestamp("2012-01-02")}
EU_FIRST_COMPLETE = {"sx5e": pd.Timestamp("2010-10-19"), "dax": pd.Timestamp("2012-01-02")}
EU_DAYS = {"sx5e": 5294, "dax": 3745}


@pytest.mark.slow
@pytest.mark.parametrize("index", EU_INDICES)
def test_eu_v2_format(index):
    s = _load(index)
    assert s.columns.equals(grid_columns())
    assert s.index.name == "date"
    assert s.index.is_monotonic_increasing and s.index.is_unique
    assert s.dtypes.unique().tolist() == [np.dtype(float)]
    assert s.index[0] == EU_FIRST[index] and s.index[-1] == pd.Timestamp("2026-10-07")
    assert len(s) == EU_DAYS[index]
    assert not surface_holdout_path(index).exists() and not flat_mask_holdout_path(index).exists()
    # complete from the first complete day, except the bad prints
    later = s.loc[EU_FIRST_COMPLETE[index] :]
    incomplete = later.index[later.isna().any(axis=1)]
    assert set(incomplete) <= {pd.Timestamp(d) for d, _ in BAD_PRINTS[index]}
    flat = load_flat_mask(flat_mask_path(index))
    assert flat.index.equals(s.index) and flat.columns.equals(s.columns)
    assert not (flat & s.isna()).to_numpy().any()


@pytest.mark.slow
def test_sx5e_wings_missing_before_2010_10_19():
    s = _load("sx5e")
    early = s.loc[:"2010-10-18"]
    wings = early.loc[:, (slice(None), [80.0, 120.0])]
    assert wings.notna().to_numpy().sum() < 20  # a single stray day (2008-10-23) carries a few wing values
    assert early.loc[:, (slice(None), [90.0, 100.0, 110.0])].notna().all().all()


@pytest.mark.slow
@pytest.mark.parametrize("index", EU_INDICES)
def test_eu_raw_matches_tidy_bands_table(index):
    """The reader in the repo gives the same values as the independent parse of the visit-3 workbooks."""
    path = dataset.ROOT / "data" / "interim" / "visita3" / "bands.parquet"
    if not path.exists():
        pytest.skip(f"{path} not available")
    from volsurf.bdh import grid_point

    tidy = pd.read_parquet(path)
    books = {book for book, _ in dataset.EU_SOURCES[index]}
    sheets = {sheet for _, sheet in dataset.EU_SOURCES[index]}
    tidy = tidy[tidy.book.isin(books) & tidy.sheet.isin(sheets) & tidy.field.str.contains("IMPVOL")]
    wide = tidy.pivot(index="date", columns="field", values="value")
    wide.columns = pd.MultiIndex.from_tuples(
        [grid_point(f) for f in wide.columns], names=["tenor", "moneyness"]
    )
    raw = raw_grid(index)
    wide = wide.reindex(index=raw.index, columns=raw.columns)
    np.testing.assert_array_equal(raw.to_numpy(), wide.to_numpy())


@pytest.mark.slow
def test_dax_short_tenors_match_superseded_workbook():
    """Where the partial first DAX request (2012-2018) has values, they equal the yearly re-download."""
    from volsurf.bdh import merge_pieces, read_bands, to_grid_piece

    path = dataset.VISIT3 / "I_DAX_R1_R2_R3_VAL.xlsx"
    if not path.exists():
        pytest.skip(f"{path} not available")
    s = raw_grid("dax")
    for tenor in ("30DAY", "3MTH", "6MTH"):
        old = merge_pieces(
            [to_grid_piece(b.frame) for b in read_bands(path, f"R1_{tenor}") if b.error is None]
        )
        old = old.dropna(how="all")
        assert len(old) > 1000
        new = s.loc[old.index, old.columns]
        same = (old.to_numpy() == new.to_numpy()) | old.isna().to_numpy()
        assert same.all()


@pytest.mark.slow
def test_sx5e_continuity_at_source_join():
    """2011-12-30 (2005-2011 workbook) to 2012-01-02 (main workbook): no lost day, and the short
    tenors move as on any other day. The 6-24 month smiles are not checked: their skew jumps at the
    join and stays high until April 2012 (no overlap to tell a source change from a real episode)."""
    s = _load("sx5e")
    last, first = pd.Timestamp("2011-12-30"), pd.Timestamp("2012-01-02")
    assert s.index.get_loc(first) == s.index.get_loc(last) + 1
    assert s.loc[[last, first]].notna().all().all()
    _assert_ordinary_move(s[["30DAY", "60DAY", "3MTH"]].diff().abs(), first, 0.995)
