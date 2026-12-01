import pandas as pd
import pytest

from volsurf import data
from volsurf.data import (
    DEFAULT_SURFACE,
    HOLDOUT_START,
    SURFACE_PATH,
    SURFACES,
    drop_holdout,
    flat_days,
    flat_mask_file,
    flat_mask_holdout_file,
    grid_shape,
    holdout_file,
    load_flat_mask,
    load_surface,
    save_partitioned,
    split_holdout,
    surface_file,
    surface_holdout_file,
)


def _frame() -> pd.DataFrame:
    index = pd.to_datetime(["2026-10-07", "2026-10-08"])
    return pd.DataFrame({"a": [1.0, 2.0]}, index=index)


def _spanning_surface_and_mask() -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.to_datetime(["2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08", "2026-10-09"])
    cols = pd.MultiIndex.from_product([["30DAY", "60DAY"], [90.0, 100.0]], names=["tenor", "moneyness"])
    surface = pd.DataFrame(
        [[20.0 + i + 0.1 * j for j in range(len(cols))] for i in range(len(index))],
        index=index,
        columns=cols,
    )
    mask = pd.DataFrame(False, index=index, columns=cols)
    mask.loc[pd.Timestamp("2026-10-07"), ("30DAY", 90.0)] = True
    mask.loc[pd.Timestamp("2026-10-09"), ("60DAY", 90.0)] = True
    return surface, mask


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
    assert surface_file(DEFAULT_SURFACE) == SURFACE_PATH
    assert flat_mask_file("spx_v2") == SURFACES["spx_v2"].with_name("surface_v2_spx_flat.pkl")
    assert surface_holdout_file("spx_v2") == SURFACES["spx_v2"].with_name("surface_v2_spx_holdout.pkl")
    assert flat_mask_holdout_file("spx_v2") == SURFACES["spx_v2"].with_name("surface_v2_spx_flat_holdout.pkl")
    with pytest.raises(ValueError, match="unknown surface"):
        surface_file("vix")
    with pytest.raises(ValueError, match="no flat-wing mask"):
        flat_mask_file("spx_v1")
    with pytest.raises(ValueError, match="no flat-wing mask"):
        flat_mask_holdout_file("spx_v1")


def test_flat_days_covers_the_day_after(tmp_path, monkeypatch):
    index = pd.bdate_range("2020-01-01", periods=6)
    mask = pd.DataFrame(False, index=index, columns=["a", "b"])
    mask.iloc[2, 1] = True
    monkeypatch.setitem(data.SURFACES, "toy_v2", tmp_path / "toy.pkl")
    mask.to_pickle(tmp_path / "toy_flat.pkl")
    assert list(flat_days("toy_v2", index)) == list(index[[2, 3]])
    assert list(flat_days("toy_v2", index[3:])) == [index[3]]  # day 2 is before the window


def test_partitioned_save_and_load_never_reads_sidecar_by_default(tmp_path, monkeypatch):
    surface, mask = _spanning_surface_and_mask()
    surf_path = tmp_path / "toy.pkl"
    mask_path = tmp_path / "toy_flat.pkl"
    monkeypatch.setitem(data.SURFACES, "toy_v2", surf_path)

    prim_s, hold_s = save_partitioned(surface, surf_path)
    prim_m, hold_m = save_partitioned(mask, mask_path)
    assert prim_s == surf_path and hold_s == holdout_file(surf_path)
    assert prim_m == mask_path and hold_m == holdout_file(mask_path)
    assert hold_s.exists() and hold_m.exists()

    # Physical separation on disk: primary strictly before HOLDOUT_START, sidecar on/after.
    raw_surf_primary = pd.read_pickle(surf_path)
    raw_surf_holdout = pd.read_pickle(hold_s)
    raw_mask_primary = pd.read_pickle(mask_path)
    raw_mask_holdout = pd.read_pickle(hold_m)
    assert (raw_surf_primary.index < HOLDOUT_START).all()
    assert (raw_surf_holdout.index >= HOLDOUT_START).all()
    assert (raw_mask_primary.index < HOLDOUT_START).all()
    assert (raw_mask_holdout.index >= HOLDOUT_START).all()

    # Spy on pd.read_pickle to prove default loaders never open or read the hold-out sidecars.
    reads: list = []
    real_read_pickle = pd.read_pickle

    def spy_read_pickle(path, *args, **kwargs):
        reads.append(path)
        return real_read_pickle(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_pickle", spy_read_pickle)

    expected_primary_s, _ = split_holdout(surface)
    expected_primary_m, _ = split_holdout(mask)
    pd.testing.assert_frame_equal(load_surface(surf_path), expected_primary_s)
    pd.testing.assert_frame_equal(load_flat_mask(mask_path), expected_primary_m)
    assert list(flat_days("toy_v2", surface.index)) == [pd.Timestamp("2026-10-07")]
    assert reads == [surf_path, mask_path, mask_path]
    assert hold_s not in reads and hold_m not in reads

    # Opt-in include_holdout=True combines primary and sidecar seamlessly (including boundary shift).
    reads.clear()
    pd.testing.assert_frame_equal(load_surface(surf_path, include_holdout=True), surface)
    pd.testing.assert_frame_equal(load_flat_mask(mask_path, include_holdout=True), mask)
    assert list(flat_days("toy_v2", surface.index, include_holdout=True)) == [
        pd.Timestamp("2026-10-07"),
        pd.Timestamp("2026-10-08"),  # previous day (2026-10-07) was flagged in primary
        pd.Timestamp("2026-10-09"),  # flagged in hold-out sidecar
    ]
    assert reads == [surf_path, hold_s, mask_path, hold_m, mask_path, hold_m]

    # Even if sidecars are unreadable/corrupt, default loading succeeds without touching them.
    monkeypatch.setattr(pd, "read_pickle", real_read_pickle)
    hold_s.write_bytes(b"corrupt holdout bytes")
    hold_m.write_bytes(b"corrupt holdout bytes")
    pd.testing.assert_frame_equal(load_surface(surf_path), expected_primary_s)
    pd.testing.assert_frame_equal(load_flat_mask(mask_path), expected_primary_m)
    assert list(flat_days("toy_v2", surface.index)) == [pd.Timestamp("2026-10-07")]


def test_legacy_mixed_pickle_supported_without_sidecar(tmp_path, monkeypatch):
    surface, mask = _spanning_surface_and_mask()
    surf_path = tmp_path / "legacy.pkl"
    mask_path = tmp_path / "legacy_flat.pkl"
    monkeypatch.setitem(data.SURFACES, "legacy_v2", surf_path)
    surface.to_pickle(surf_path)
    mask.to_pickle(mask_path)
    assert not holdout_file(surf_path).exists()
    assert not holdout_file(mask_path).exists()

    expected_primary_s, _ = split_holdout(surface)
    expected_primary_m, _ = split_holdout(mask)
    pd.testing.assert_frame_equal(load_surface(surf_path), expected_primary_s)
    pd.testing.assert_frame_equal(load_flat_mask(mask_path), expected_primary_m)
    assert list(flat_days("legacy_v2", surface.index)) == [pd.Timestamp("2026-10-07")]

    pd.testing.assert_frame_equal(load_surface(surf_path, include_holdout=True), surface)
    pd.testing.assert_frame_equal(load_flat_mask(mask_path, include_holdout=True), mask)
    assert list(flat_days("legacy_v2", surface.index, include_holdout=True)) == [
        pd.Timestamp("2026-10-07"),
        pd.Timestamp("2026-10-08"),
        pd.Timestamp("2026-10-09"),
    ]


def test_save_partitioned_removes_stale_sidecar(tmp_path):
    surface, _ = _spanning_surface_and_mask()
    surf_path = tmp_path / "toy.pkl"
    _, sidecar = save_partitioned(surface, surf_path)
    assert sidecar is not None and sidecar.exists()

    pre_only = drop_holdout(surface)
    _, new_sidecar = save_partitioned(pre_only, surf_path)
    assert new_sidecar is None
    assert not sidecar.exists()
    pd.testing.assert_frame_equal(load_surface(surf_path, include_holdout=True), pre_only)


def test_load_partitioned_rejects_conflicting_stale_and_duplicate_partitions(tmp_path):
    surface, _ = _spanning_surface_and_mask()
    primary_df, holdout_df = split_holdout(surface)

    # 1. Conflicting legacy mixed primary + hold-out sidecar both present.
    conflict_path = tmp_path / "conflict.pkl"
    surface.to_pickle(conflict_path)
    holdout_df.to_pickle(holdout_file(conflict_path))
    # Default loader still ignores the sidecar and drops hold-out rows safely.
    pd.testing.assert_frame_equal(load_surface(conflict_path), primary_df)
    with pytest.raises(ValueError, match="conflicting partitions"):
        load_surface(conflict_path, include_holdout=True)

    # 2. Stale/mispartitioned sidecar containing a pre-hold-out date.
    stale_path = tmp_path / "stale.pkl"
    primary_df.to_pickle(stale_path)
    surface.to_pickle(holdout_file(stale_path))
    with pytest.raises(ValueError, match="pre-hold-out date"):
        load_surface(stale_path, include_holdout=True)

    # 3. Sidecar with mismatched columns.
    bad_cols_path = tmp_path / "bad_cols.pkl"
    primary_df.to_pickle(bad_cols_path)
    holdout_df.iloc[:, :-1].to_pickle(holdout_file(bad_cols_path))
    with pytest.raises(ValueError, match="columns do not match"):
        load_surface(bad_cols_path, include_holdout=True)

    # 4. Duplicate dates in primary or sidecar, and unsorted dates.
    dup_primary_path = tmp_path / "dup_primary.pkl"
    pd.concat([primary_df, primary_df.iloc[[-1]]]).to_pickle(dup_primary_path)
    with pytest.raises(ValueError, match="duplicate date"):
        load_surface(dup_primary_path)

    dup_sidecar_path = tmp_path / "dup_sidecar.pkl"
    primary_df.to_pickle(dup_sidecar_path)
    pd.concat([holdout_df, holdout_df.iloc[[0]]]).to_pickle(holdout_file(dup_sidecar_path))
    with pytest.raises(ValueError, match="duplicate date"):
        load_surface(dup_sidecar_path, include_holdout=True)

    unsorted_path = tmp_path / "unsorted.pkl"
    primary_df.iloc[::-1].to_pickle(unsorted_path)
    with pytest.raises(ValueError, match="sorted ascending"):
        load_surface(unsorted_path)

    # 5. Empty sidecar and empty primary edge cases.
    empty_sidecar_path = tmp_path / "empty_sidecar.pkl"
    primary_df.to_pickle(empty_sidecar_path)
    holdout_df.iloc[:0].to_pickle(holdout_file(empty_sidecar_path))
    pd.testing.assert_frame_equal(load_surface(empty_sidecar_path, include_holdout=True), primary_df)

    empty_primary_path = tmp_path / "empty_primary.pkl"
    primary_df.iloc[:0].to_pickle(empty_primary_path)
    holdout_df.to_pickle(holdout_file(empty_primary_path))
    pd.testing.assert_frame_equal(load_surface(empty_primary_path, include_holdout=True), holdout_df)

    # 6. save_partitioned refuses duplicate or unsorted input without writing files.
    refused = tmp_path / "refused.pkl"
    with pytest.raises(ValueError, match="duplicate date"):
        save_partitioned(pd.concat([surface, surface.iloc[[-1]]]), refused)
    with pytest.raises(ValueError, match="sorted ascending"):
        save_partitioned(surface.iloc[::-1], refused)
    assert not refused.exists()
