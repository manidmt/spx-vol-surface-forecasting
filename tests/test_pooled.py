"""Pooled training of the Torch trainer on several stacked surfaces."""

import numpy as np
import pandas as pd
import pytest
from leakage import assert_no_leakage, leakage_dates

from volsurf import run
from volsurf.io import load_run
from volsurf.models.cnn import make_cnn
from volsurf.models.torch_base import split_surfaces
from volsurf.protocol import walk_forward

TEST_START = pd.Timestamp("2020-06-01")


def tiny_cnn(**kwargs):
    params = dict(seeds=1, epochs=3, patience=2, channels=4, device="cpu", deterministic=True)
    return make_cnn("tiny", **{**params, **kwargs})


def stack(*surfaces: pd.DataFrame, names=("spx", "ndx", "rut")) -> pd.DataFrame:
    return pd.concat(surfaces, axis=1, keys=list(names[: len(surfaces)]), names=["surface"])


def other_surface(surface: pd.DataFrame) -> pd.DataFrame:
    """A second surface on the same dates with different dynamics."""
    rng = np.random.default_rng(7)
    steps = rng.normal(scale=0.3, size=surface.shape)
    values = 25.0 + np.cumsum(steps, axis=0)
    return pd.DataFrame(values, index=surface.index, columns=surface.columns)


def test_split_surfaces(synthetic_surface):
    assert split_surfaces(synthetic_surface)[0] is synthetic_surface
    other = other_surface(synthetic_surface)
    blocks = split_surfaces(stack(synthetic_surface, other))
    assert len(blocks) == 2
    pd.testing.assert_frame_equal(blocks[0], synthetic_surface)
    pd.testing.assert_frame_equal(blocks[1], other)


def test_split_surfaces_rejects_bad_stacks(synthetic_surface):
    stacked = stack(synthetic_surface, other_surface(synthetic_surface))
    with pytest.raises(ValueError, match="'surface'"):
        split_surfaces(stacked.rename_axis(columns=["index", "tenor", "moneyness"]))
    with pytest.raises(ValueError, match="same grid"):
        split_surfaces(stacked.drop(columns=[("ndx", "30DAY", 80.0)]))
    shuffled = stacked.iloc[:, np.r_[0, 63, 1:63, 64:126]]
    with pytest.raises(ValueError, match="contiguous"):
        split_surfaces(shuffled)


def test_pooled_scaling_is_per_surface(synthetic_surface):
    """An affine copy of a surface is standardised to the same pairs, so it gets the same forecast."""
    history = synthetic_surface.iloc[:200]
    model = tiny_cnn()
    model.fit(stack(history, 2 * history + 5))
    change = model.predict_change(stack(history, 2 * history + 5))
    assert change.shape == (126,)
    np.testing.assert_allclose(change[63:], 2 * change[:63], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(model.stats[1]["sd_y"], 2 * model.stats[0]["sd_y"], rtol=1e-5)
    np.testing.assert_allclose(model.sd_y, model.stats[0]["sd_y"])


def test_pooled_training_uses_every_surface(synthetic_surface, monkeypatch):
    history = synthetic_surface.iloc[:200]
    other = other_surface(history)
    other.iloc[:60] = np.nan  # fewer pairs on the second surface
    single = tiny_cnn()
    single.fit(history)
    pooled = tiny_cnn()
    seen = []
    train = pooled._train

    def capture(inputs, targets, seed, n_tenors, n_moneyness, penalty, n_val):
        seen.append((len(targets), n_val))
        return train(inputs, targets, seed, n_tenors, n_moneyness, penalty, n_val)

    monkeypatch.setattr(pooled, "_train", capture)
    pooled.fit(stack(history, other))
    n_first, n_second = pooled.fit_log[0]["n_pairs_by_surface"]
    assert n_first == single.fit_log[0]["n_pairs"]
    assert 0 < n_second < n_first
    assert pooled.fit_log[0]["n_pairs"] == n_first + n_second
    assert seen == [(n_first + n_second, pooled._n_val(n_first) + pooled._n_val(n_second))]
    assert not np.allclose(pooled.predict_change(stack(history, other))[:63], single.predict_change(history))


def test_pooled_rejects_mismatches(synthetic_surface):
    history = synthetic_surface.iloc[:200]
    stacked = stack(history, other_surface(history))
    model = tiny_cnn()
    model.fit(stacked)
    with pytest.raises(ValueError, match="fitted on 2 surfaces"):
        model.predict_change(history)
    with pytest.raises(ValueError, match="exogenous"):
        exog = pd.DataFrame({"z": np.arange(len(stacked), dtype=float)}, index=stacked.index)
        tiny_cnn(n_exog=1).fit(stacked, exog)
    short = other_surface(history)
    short.iloc[:-22] = np.nan  # 16 pairs: too few for a validation split of 20
    with pytest.raises(ValueError, match="usable training pairs"):
        tiny_cnn().fit(stack(history, short))


def test_pooled_walk_forward_has_no_leakage(synthetic_surface):
    surface = synthetic_surface.loc[:"2020-08-31"]
    stacked = stack(surface, other_surface(surface))
    out = walk_forward(tiny_cnn(), stacked, TEST_START)
    assert out.columns.equals(stacked.columns)
    assert out.notna().any(axis=1).all()
    assert_no_leakage(tiny_cnn, stacked, TEST_START, leakage_dates(stacked, TEST_START))


# --- runner ----------------------------------------------------------------------------------

TINY = (
    'kind = "cnn"\ntest_start = "2020-06-01"\n'
    '[params]\nseeds = 1\nepochs = 2\npatience = 1\nchannels = 4\ndevice = "cpu"\ndeterministic = true\n'
)


@pytest.fixture
def pooled_data(monkeypatch, synthetic_surface):
    from volsurf.data import SURFACES

    surface = synthetic_surface.loc[:"2020-08-31"]
    surfaces = {SURFACES["spx_v2"]: surface, SURFACES["ndx_v2"]: other_surface(surface)}
    monkeypatch.setattr(run, "load_surface", lambda path, include_holdout=False: surfaces[path])
    return surface, surfaces[SURFACES["ndx_v2"]]


def _write(tmp_path, head: str) -> str:
    path = tmp_path / "pooled.toml"
    path.write_text(head + TINY)
    return str(path)


def test_run_pooled_saves_one_run_per_surface(tmp_path, pooled_data):
    spx, ndx = pooled_data
    config = _write(tmp_path, 'name = "pooled"\npool = ["spx_v2", "ndx_v2"]\n')
    dirs = run.main([config, "--runs-dir", str(tmp_path / "runs")])
    assert [d.name for d in dirs] == ["pooled_spx_v2", "pooled_ndx_v2"]
    model = make_cnn("pooled", seeds=1, epochs=2, patience=1, channels=4, device="cpu", deterministic=True)
    expected = walk_forward(model, stack(spx, ndx, names=("spx_v2", "ndx_v2")), TEST_START)
    for run_dir, surface in zip(dirs, ["spx_v2", "ndx_v2"], strict=True):
        preds, meta = load_run(run_dir)
        pd.testing.assert_frame_equal(preds, expected[surface], check_freq=False)
        assert meta["surface"] == surface and meta["pool"] == ["spx_v2", "ndx_v2"]
        assert meta["fit_log"][0]["n_pairs_by_surface"] == model.fit_log[0]["n_pairs_by_surface"]


@pytest.mark.parametrize(
    ("head", "match"),
    [
        ('name = "p"\npool = ["spx_v2"]\n', "two or more"),
        ('name = "p"\npool = ["spx_v2", "spx_v2"]\n', "repeated"),
        ('name = "p"\npool = ["spx_v2", "vix"]\n', "unknown surface"),
        ('name = "p"\nsurface = "spx_v2"\npool = ["spx_v2", "ndx_v2"]\n', "not both"),
    ],
)
def test_run_rejects_bad_pools(tmp_path, pooled_data, capsys, head, match):
    with pytest.raises(SystemExit):
        run.main([_write(tmp_path, head), "--runs-dir", str(tmp_path / "runs")])
    assert match in capsys.readouterr().err


def test_run_rejects_pool_for_other_kinds_and_exog(tmp_path, pooled_data, capsys):
    path = tmp_path / "p.toml"
    path.write_text(
        'name = "p"\nkind = "persistence"\ntest_start = "2020-06-01"\npool = ["spx_v2", "ndx_v2"]\n'
    )
    with pytest.raises(SystemExit):
        run.main([str(path), "--runs-dir", str(tmp_path / "runs")])
    assert "only supported by the kinds" in capsys.readouterr().err
    path.write_text('name = "p"\npool = ["spx_v2", "ndx_v2"]\n' + TINY + 'exog = ["calendar"]\n')
    with pytest.raises(SystemExit):
        run.main([str(path), "--runs-dir", str(tmp_path / "runs")])
    assert "pool cannot be combined with exog" in capsys.readouterr().err


def test_run_rejects_pools_on_different_calendars(tmp_path, monkeypatch, synthetic_surface, capsys):
    surface = synthetic_surface.loc[:"2020-08-31"]
    monkeypatch.setattr(
        run,
        "load_surface",
        lambda path, include_holdout=False: surface if "spx" in path.name else surface.iloc[1:],
    )
    with pytest.raises(SystemExit):
        run.main([_write(tmp_path, 'name = "p"\npool = ["spx_v2", "ndx_v2"]\n'), "--runs-dir", str(tmp_path)])
    assert "calendar" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["cnn_conv_head", "convlstm"])
def test_pooled_configs_change_only_the_surfaces(model):
    """The pooled configs keep the frozen long-sample model and only pool the three surfaces."""
    import tomllib
    from pathlib import Path

    configs = Path(__file__).resolve().parents[1] / "configs"
    long = tomllib.loads((configs / "long" / f"{model}.toml").read_text())
    pooled = tomllib.loads((configs / "pooled" / f"{model}_pooled.toml").read_text())
    assert pooled.pop("pool") == ["spx_v2", "ndx_v2", "rut_v2"]
    assert pooled.pop("name") == f"{model}_pooled" and pooled.pop("test_start") == "2013-01-01"
    for key in ("name", "surface", "test_start"):
        long.pop(key)
    assert pooled == long
