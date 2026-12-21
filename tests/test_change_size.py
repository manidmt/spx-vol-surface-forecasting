import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volsurf import change_size as cs


def simulated_surface(n=700, seed=0, points=((7, 9))):
    """A surface whose changes have a persistent, common, known scale."""
    rng = np.random.default_rng(seed)
    tenors = ["30DAY", "60DAY", "3MTH", "6MTH", "12MTH", "18MTH", "24MTH"]
    money = [80.0, 90.0, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0, 120.0]
    cols = pd.MultiIndex.from_product([tenors, money], names=["tenor", "moneyness"])
    h = np.zeros(n)
    for t in range(1, n):
        h[t] = 0.97 * h[t - 1] + 0.2 * rng.normal()
    y = 0.05 * np.exp(h)[:, None] * rng.laplace(size=(n, 63))
    index = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(60 + np.cumsum(y, axis=0), index=index, columns=cols)


def test_log_linear_scale_recovers_the_coefficients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20_000, 2, 2))
    true = np.array([[0.3, 0.5, -0.2], [-1.0, 0.0, 0.4]])
    eta = true[:, 0] + (X * true[:, 1:]).sum(axis=2)
    size = np.exp(eta) * rng.exponential(size=eta.shape)
    size[::7, 0] = np.nan
    model = cs.LogLinearScale().fit(X, size)
    slope = model.beta[:, 1:] / model.sd
    np.testing.assert_allclose(slope, true[:, 1:], atol=0.03)
    np.testing.assert_allclose(model.beta[:, 0] - (slope * model.mu).sum(axis=1), true[:, 0], atol=0.03)


def test_log_linear_scale_does_not_extrapolate():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, size=(500, 1, 1))
    model = cs.LogLinearScale().fit(X, np.exp(X[:, :, 0]) * rng.exponential(size=(500, 1)))
    far = model.log_scale(np.full((1, 1, 1), 50.0))
    np.testing.assert_allclose(far, model.log_scale(X.max(axis=0, keepdims=True)))


def test_inputs_and_scales_do_not_use_the_day_being_forecast_or_later():
    s = simulated_surface(400)
    prices = pd.DataFrame({"PX_LAST": s.iloc[:, 0], "PX_HIGH": s.iloc[:, 0] + 1, "PX_LOW": s.iloc[:, 0] - 1})
    day, start = 330, s.index[260]
    s2, p2 = s.copy(), prices.copy()
    s2.iloc[day:] += 25.0 * np.arange(1, len(s) - day + 1)[:, None]
    p2.iloc[day:] *= 1.5
    out = []
    for a, b in ((s, prices), (s2, p2)):
        X = cs.with_market(cs.own_inputs(a), cs.market_inputs(b, a.index))
        lin = cs.walk_forward_scale(X, a.diff(), start)
        month = a.index[day].to_period("M").to_timestamp()
        net, _ = cs.walk_forward_net(a, X, month, a.index[day + 1], seeds=1, epochs=2, device="cpu")
        out.append((lin.loc[: a.index[day]], net.loc[: a.index[day]]))
    pd.testing.assert_frame_equal(out[0][0], out[1][0])
    pd.testing.assert_frame_equal(out[0][1], out[1][1], rtol=1e-5)


def test_untrained_network_is_the_linear_model():
    s = simulated_surface(300)
    X = cs.own_inputs(s)
    net, log = cs.walk_forward_net(
        s, X, s.index[280], s.index[290], seeds=1, epochs=0 + 1, patience=1, device="cpu"
    )
    model = cs.ScaleNet(seeds=1, epochs=1, device="cpu")
    size, ch = s.diff().abs().to_numpy(), cs.grid_channels(s)
    model.fit(ch[:280], X[:280], size[:280])
    for p in model.nets[0].head.parameters():
        p.data.zero_()
    rows = np.arange(280, 285)
    np.testing.assert_allclose(model.log_scale(ch, X, rows), model.linear.log_scale(X[rows]))
    assert all(e["val_net"] <= e["val_linear"] for e in log)
    assert len(net) == 10


def test_filtered_quantiles_match_numpy_and_are_causal():
    rng = np.random.default_rng(3)
    y, s = rng.normal(size=(60, 2)), rng.uniform(1, 2, size=(60, 2))
    q = cs.filtered_quantiles(y, s, 20, cs.LEVELS)
    expected = np.quantile((y / s)[:45], cs.LEVELS, axis=0).T * s[45][:, None]
    np.testing.assert_allclose(q[45], expected)
    w = cs.filtered_quantiles(y, np.ones_like(y), 20, cs.LEVELS, window=20)
    np.testing.assert_allclose(w[45], np.quantile(y[25:45], cs.LEVELS, axis=0).T)
    assert np.isnan(q[:20]).all()


def test_crps_of_the_true_distribution_is_lower_and_close_to_the_exact_value():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(200_000, 1))
    true = np.broadcast_to(stats.norm.ppf(cs.LEVELS), (len(y), 1, len(cs.LEVELS)))
    good = cs.crps(y, true).mean()
    assert good < cs.crps(y, 1.3 * true).mean() and good < cs.crps(y, 0.7 * true).mean()
    assert good == pytest.approx(
        1 / np.sqrt(np.pi), rel=0.06
    )  # E|X - X'| / 2; the 19 levels leave the tails out


def test_network_trains_when_a_point_starts_late_and_misses_days():
    s = simulated_surface(300)
    s.iloc[:90, 0] = np.nan
    s.iloc[150:160, 0] = np.nan
    net, log = cs.walk_forward_net(
        s, cs.own_inputs(s), s.index[280], s.index[290], seeds=1, epochs=5, device="cpu"
    )
    assert np.isfinite(net).all(axis=None)
    assert np.isfinite(log[0]["val_net"]) and log[0]["val_net"] <= log[0]["val_linear"]
