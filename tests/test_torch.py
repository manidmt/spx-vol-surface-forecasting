import numpy as np
import pandas as pd
import pytest
import torch
from leakage import assert_no_leakage, leakage_dates

from volsurf.models.cnn import SurfaceCNN, make_cnn
from volsurf.models.torch_base import TorchForecaster, make_windows
from volsurf.protocol import refit_schedule, walk_forward

TEST_START = pd.Timestamp("2020-06-01")


def tiny_cnn():
    return make_cnn("tiny", seeds=1, epochs=3, patience=2, channels=4, device="cpu", deterministic=True)


def test_make_windows_shapes_and_content():
    levels = np.arange(12 * 2 * 3, dtype=float).reshape(12, 2, 3) ** 1.5
    X = make_windows(levels, 5)
    assert X.shape == (12, 2, 5, 2, 3)
    assert X.dtype == np.float32
    assert np.isnan(X[:5]).all()
    assert np.isfinite(X[5:]).all()
    np.testing.assert_allclose(X[7, 1], levels[3:8], rtol=1e-6)
    np.testing.assert_allclose(X[7, 0], levels[3:8] - levels[2:7], rtol=1e-6)


@pytest.mark.parametrize("head", ["conv", "dense"])
def test_untrained_cnn_is_persistence(head):
    net = SurfaceCNN(7, 9, head=head)
    out = net(torch.randn(4, 2, 5, 7, 9))
    assert out.shape == (4, 63)
    assert torch.all(out == 0)


def test_linear_cnn_is_affine():
    torch.manual_seed(0)
    net = SurfaceCNN(7, 9, channels=4, activation="identity")
    torch.nn.init.normal_(net.head.weight)  # the zero head would make any network look affine
    x, y, zero = torch.randn(2, 2, 5, 7, 9), torch.randn(2, 2, 5, 7, 9), torch.zeros(2, 2, 5, 7, 9)
    with torch.no_grad():
        f0 = net(zero)
        combined = net(2.0 * x - 0.5 * y) - f0
        expected = 2.0 * (net(x) - f0) - 0.5 * (net(y) - f0)
    torch.testing.assert_close(combined, expected, rtol=1e-4, atol=1e-5)
    assert not any(isinstance(m, torch.nn.GELU) for m in net.modules())


def test_gelu_cnn_is_not_affine():
    torch.manual_seed(0)
    net = SurfaceCNN(7, 9, channels=4)
    torch.nn.init.normal_(net.head.weight)
    x, zero = torch.randn(2, 2, 5, 7, 9), torch.zeros(2, 2, 5, 7, 9)
    with torch.no_grad():
        assert not torch.allclose(net(2.0 * x) - net(zero), 2.0 * (net(x) - net(zero)), rtol=1e-3)


def test_make_cnn_passes_the_activation():
    net = make_cnn("lin", activation="identity").net_factory(7, 9)
    assert not any(isinstance(m, torch.nn.GELU) for m in net.modules())


def test_cnn_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        SurfaceCNN(7, 9, activation="relu")
    with pytest.raises(ValueError, match="activation"):
        make_cnn("x", activation="relu")  # fails at configuration, not at the first fit


def test_cnn_no_leakage(synthetic_surface):
    surface = synthetic_surface.loc[:"2020-08-31"]  # three refits
    assert_no_leakage(tiny_cnn, surface, TEST_START, leakage_dates(surface, TEST_START))


def test_cnn_fit_log(synthetic_surface):
    model = tiny_cnn()
    out = walk_forward(model, synthetic_surface, TEST_START)
    assert not torch.are_deterministic_algorithms_enabled()  # global setting restored
    schedule = refit_schedule(synthetic_surface.index, TEST_START)
    assert len(model.fit_log) == len(schedule)
    index = synthetic_surface.index
    for entry, (refit_date, _) in zip(model.fit_log, schedule, strict=True):
        assert entry["refit"] == index[index < refit_date][-1]
        assert len(entry["epochs"]) == 1
    # the NaN row at position 400 only breaks the forecast for the next day (raw t-1 level)
    undefined = out.index == index[401]
    assert out[~undefined].notna().all().all()
    assert out[undefined].isna().all().all()


class CountingFactory:
    """Network factory that counts how many networks were built."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, n_tenors: int, n_moneyness: int) -> SurfaceCNN:
        self.calls += 1
        return SurfaceCNN(n_tenors, n_moneyness, channels=4)


def _small_trainer(factory: CountingFactory) -> TorchForecaster:
    return TorchForecaster("small", factory, lookback=2, seeds=1, epochs=2, patience=1, device="cpu")


@pytest.mark.parametrize("n_rows", [19, 23, 24])
def test_fit_rejects_too_few_training_pairs(synthetic_surface, n_rows):
    # lookback 2: rows 2 .. n_rows-2 are usable pairs; 20 go to validation and the scales need 2 more
    history = synthetic_surface.iloc[:n_rows]
    factory = CountingFactory()
    with pytest.raises(ValueError, match=rf"small.*{history.index[-1].date()}.*training pairs"):
        _small_trainer(factory).fit(history)
    assert factory.calls == 0


def test_fit_accepts_smallest_valid_history(synthetic_surface):
    factory = CountingFactory()
    model = _small_trainer(factory)
    model.fit(synthetic_surface.iloc[:25])  # 22 pairs: 20 for validation, 2 for training
    assert factory.calls == 1


def test_fit_rejects_flat_target_point(synthetic_surface):
    history = synthetic_surface.iloc[:120].copy()
    history.iloc[:, 5] = 20.0  # (30DAY, 102.5) never moves
    factory = CountingFactory()
    with pytest.raises(
        ValueError, match=rf"small.*{history.index[-1].date()}.*standard deviation.*30DAY.*102.5"
    ):
        _small_trainer(factory).fit(history)
    assert factory.calls == 0


def test_seed_offset_changes_the_seeds(synthetic_surface):
    history = synthetic_surface.iloc[:200]

    def forecast(offset: int) -> np.ndarray:
        model = make_cnn("t", seeds=2, epochs=3, patience=2, channels=4, device="cpu", seed_offset=offset)
        model.fit(history)
        return model.predict_change(history)

    np.testing.assert_array_equal(forecast(0), forecast(0))
    assert not np.allclose(forecast(0), forecast(1))
    # seed 1 of offset 0 is seed 0 of offset 1: one-seed models with those seeds agree
    one = make_cnn("t", seeds=1, epochs=3, patience=2, channels=4, device="cpu", seed_offset=1)
    one.fit(history)
    two = make_cnn("t", seeds=2, epochs=3, patience=2, channels=4, device="cpu")
    two.fit(history)
    np.testing.assert_allclose(
        one.nets[0](one._scale(np.zeros((1, 2, 5, 7, 9), dtype=np.float32))).detach().numpy() * one.sd_y,
        two.nets[1](two._scale(np.zeros((1, 2, 5, 7, 9), dtype=np.float32))).detach().numpy() * two.sd_y,
        rtol=1e-5,
        atol=1e-6,
    )


def test_train_window_uses_only_the_last_rows(synthetic_surface):
    history = synthetic_surface.iloc[:300]
    full = _small_trainer(CountingFactory())
    full.fit(history)
    windowed = TorchForecaster(
        "small", CountingFactory(), lookback=2, seeds=1, epochs=2, patience=1, device="cpu", train_window=100
    )
    windowed.fit(history)
    assert windowed.fit_log[0]["n_pairs"] == 99  # the last row has no next day
    assert full.fit_log[0]["n_pairs"] == 300 - 3  # rows 2 .. 298
    # the scaling statistics come from the window only, without its 20-pair early-stopping split
    recent = history.iloc[-101:].diff().shift(-1).to_numpy()[1:-1][:-20]
    np.testing.assert_allclose(windowed.sd_y, recent.std(axis=0), rtol=1e-4)


@pytest.mark.parametrize("kwargs", [{"seed_offset": -1}, {"seed_offset": 1.5}, {"train_window": 0}])
def test_rejects_bad_seed_offset_and_window(kwargs):
    with pytest.raises(ValueError):
        TorchForecaster("x", CountingFactory(), **kwargs)


@pytest.mark.parametrize("scale_rows", ["training", "all"])
def test_scaling_statistics_ignore_the_validation_split(synthetic_surface, scale_rows):
    """Changing the last level moves only a validation target, so only the legacy stats see it."""
    history = synthetic_surface.iloc[:200]
    shocked = history.copy()
    shocked.iloc[-1] += 5.0
    common = dict(seeds=1, epochs=1, patience=1, device="cpu", scale_rows=scale_rows)
    base, moved = make_cnn("a", channels=2, **common), make_cnn("b", channels=2, **common)
    base.fit(history)
    moved.fit(shocked)
    same = np.allclose(base.sd_y, moved.sd_y)
    assert same == (scale_rows == "training")
    for key in ("sd_change", "mu_level", "sd_level"):
        assert base.stats[0][key] == moved.stats[0][key]


def test_rejects_unknown_scale_rows():
    with pytest.raises(ValueError, match="scale_rows"):
        make_cnn("x", scale_rows="validation")


def test_skip_flat_targets_ignores_the_value_of_flat_points(synthetic_surface):
    """Flat points keep their place in the inputs but their targets must not reach the fit."""
    surface = synthetic_surface.iloc[:200].copy()
    col = surface.columns.get_loc(("30DAY", 120.0))
    inner = surface.columns.get_loc(("30DAY", 110.0))
    surface.iloc[50:60, col] = surface.iloc[50:60, inner]
    model = make_cnn("m", seeds=1, epochs=2, channels=4, device="cpu", skip_flat_targets=True)
    seen = {}

    def spy(inputs, Y, *args, **kwargs):
        seen["Y"] = Y.clone()
        return TorchForecaster._train(model, inputs, Y, *args, **kwargs)

    model._train = spy
    model.fit(surface)
    missing = ~torch.isfinite(seen["Y"])
    # targets of the changes 49->50, ..., 59->60: eleven days, that point only
    assert missing.sum() == 11
    assert missing[:, col].sum() == 11
    assert np.isfinite(model.predict_change(surface)).all()


def test_skip_flat_targets_keeps_days_with_a_missing_point(synthetic_surface):
    surface = synthetic_surface.iloc[:200].copy()
    surface.loc[surface.index[80:90], ("30DAY", 80.0)] = np.nan
    pairs = {}
    for skip in (False, True):
        model = make_cnn("m", seeds=1, epochs=1, channels=4, device="cpu", skip_flat_targets=skip)
        model.fit(surface)
        pairs[skip] = model.fit_log[-1]["n_pairs"]
    assert pairs[True] - pairs[False] == 11
