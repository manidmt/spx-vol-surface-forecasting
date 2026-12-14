import numpy as np
import pandas as pd
import pytest

from volsurf import mark_noise as mn
from volsurf.straddle_monthly import block_bootstrap_means

T = pd.Timestamp
COLS = pd.MultiIndex.from_product([mn.TENORS, mn.MONEYNESS])


def surface_from(fn, dates) -> pd.DataFrame:
    """Surface whose node (tenor, x) on date d is ``fn(d_index, days, x)``."""
    rows = []
    for i, _ in enumerate(dates):
        rows.append([fn(i, mn.DAYS[k], x) for k in range(len(mn.TENORS)) for x in mn.MONEYNESS])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=COLS)


# --- interpolation --------------------------------------------------------------------------


def test_interpolate_returns_node_values():
    surf = surface_from(lambda i, d, x: 10 + d / 100 + x / 10, [T("2024-01-02")])
    cube = mn.surface_cube(surf)
    for k, t in enumerate(mn.TENORS):
        for x in mn.MONEYNESS:
            got = mn.interpolate(cube, [x], [mn.DAYS[k]])[0]
            assert got == pytest.approx(surf[(t, x)].iloc[0])


def test_interpolate_linear_in_moneyness_and_total_variance():
    surf = surface_from(lambda i, d, x: 15 + 0.01 * d + 0.3 * (100 - x), [T("2024-01-02")])
    cube = mn.surface_cube(surf)
    x, tau = 96.0, 45.0  # between 95 and 97.5; between 30 and 60 days
    s = {d: 15 + 0.01 * d + 0.3 * (100 - x) for d in (30.0, 60.0)}  # smile is linear in x: exact
    w = s[30.0] ** 2 * 30 + (tau - 30) / 30 * (s[60.0] ** 2 * 60 - s[30.0] ** 2 * 30)
    assert mn.interpolate(cube, [x], [tau])[0] == pytest.approx(np.sqrt(w / tau))


def test_interpolate_no_extrapolation_unless_short_flat():
    surf = surface_from(lambda i, d, x: 20 + 0.1 * (100 - x) + d / 365, [T("2024-01-02")] * 1)
    cube = np.repeat(mn.surface_cube(surf), 5, axis=0)
    x = np.array([79.9, 120.1, 100.0, 100.0, 100.0])
    tau = np.array([60.0, 60.0, 29.0, 731.0, 30.0])
    got = mn.interpolate(cube, x, tau)
    assert np.isnan(got[:4]).all() and np.isfinite(got[4])
    flat = mn.interpolate(cube, x, tau, short_flat=True)
    assert np.isnan(flat[[0, 1, 3]]).all()
    assert flat[2] == pytest.approx(surf[("30DAY", 100.0)].iloc[0])  # 30D vol kept below 30 days


def test_interpolate_missing_node_gives_nan():
    surf = surface_from(lambda i, d, x: 20.0, [T("2024-01-02")])
    surf[("60DAY", 100.0)] = np.nan
    cube = mn.surface_cube(surf)
    assert np.isnan(mn.interpolate(cube, [99.0], [40.0])[0])
    assert np.isfinite(mn.interpolate(cube, [92.0], [40.0])[0])


# --- the mark follows the contract ------------------------------------------------------------


def contract_obs(dates, expiry, strike, iv):
    return pd.DataFrame(
        {
            "date": dates[:-1],
            "next": dates[1:],
            "expiry": expiry,
            "strike": strike,
            "iv0": iv[:-1],
            "iv1": iv[1:],
            "unit": np.arange(len(dates) - 1),
        }
    )


def test_mark_follows_contract_moneyness_and_roll_down():
    dates = pd.DatetimeIndex([T("2024-01-02"), T("2024-01-03"), T("2024-01-04")])
    # static surface: vol depends on moneyness and tenor only; any mark change comes from the contract
    surf = surface_from(lambda i, d, x: 20 - 0.2 * (x - 100) + 5 * np.sqrt(30 / d), dates)
    close = pd.Series([4000.0, 4080.0, 4040.0], index=dates)
    expiry, strike = T("2024-03-02"), 4000.0
    obs = contract_obs(dates, expiry, strike, np.array([20.0, 19.0, 19.5]))
    frame, counts = mn.build_frame(obs, surf, close, preds={})
    assert counts["kept"] == 2
    cube = mn.surface_cube(surf)
    for r in frame.itertuples():
        x1 = 100 * strike / close[r.next]
        tau1 = (expiry - r.next).days
        assert r.x1 == pytest.approx(x1) and r.tau1 == tau1
        assert r.m1 == pytest.approx(mn.interpolate(cube[:1], [x1], [tau1])[0])
    # spot up 2 % -> moneyness down -> vol up along the skew, plus one day of roll-down
    first = frame.iloc[0]
    assert first.dm > 0
    assert first.dm == pytest.approx(
        mn.interpolate(cube[:1], [first.x1], [first.tau1])[0]
        - mn.interpolate(cube[:1], [100.0], [first.tau0])[0]
    )
    assert first.g == pytest.approx(first.m0 - 20.0)
    assert first.dc == pytest.approx(-1.0)


def test_forecast_reads_next_day_prediction_at_todays_coordinates():
    dates = pd.DatetimeIndex([T("2024-01-02"), T("2024-01-03")])
    surf = surface_from(lambda i, d, x: 20 - 0.2 * (x - 100), dates)
    preds = surface_from(lambda i, d, x: 21 - 0.2 * (x - 100) + 10 * i, dates)  # pred for 01-03 is 31 at ATM
    close = pd.Series([4000.0, 3900.0], index=dates)
    obs = contract_obs(dates, T("2024-03-01"), 4000.0, np.array([20.0, 21.0]))
    frame, _ = mn.build_frame(obs, surf, close, preds={"model": preds})
    r = frame.iloc[0]
    assert r.x0 == pytest.approx(100.0)
    assert r.f_model == pytest.approx(31.0 - 20.0)  # not at x1 = 102.6


def test_build_frame_drops_non_consecutive_and_counts():
    dates = pd.DatetimeIndex([T("2024-01-02"), T("2024-01-03"), T("2024-01-04"), T("2024-01-05")])
    surf = surface_from(lambda i, d, x: 20.0, dates)
    close = pd.Series(4000.0, index=dates)
    obs = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[0], dates[2]],
            "next": [dates[1], dates[3], dates[1], dates[3]],
            "expiry": [T("2024-02-20"), T("2024-02-20"), T("2024-01-20"), T("2024-02-20")],
            "strike": [4000.0, 4000.0, 4000.0, 5000.0],
            "iv0": [20.0, 20.0, 20.0, 20.0],
            "iv1": [20.0, 20.0, 20.0, 20.0],
            "unit": [0, 1, 2, 3],
        }
    )
    frame, counts = mn.build_frame(obs, surf, close, preds={})
    # row 1 skips a session; row 2 is below 30 days; row 3 is at 125 % moneyness
    assert counts == {
        "input": 4, "not_next_session": 1, "no_contract_iv": 0, "no_close": 0, "no_mark": 2, "kept": 1,
    }  # fmt: skip
    assert frame["unit"].tolist() == [0]
    _, flat = mn.build_frame(obs, surf, close, preds={}, short_flat=True)
    assert flat["kept"] == 2


def test_path_pairs():
    idx = pd.DatetimeIndex([T("2024-01-02"), T("2024-01-03"), T("2024-01-05")])
    path = pd.DataFrame({"iv": [20.0, 21.0, 19.0]}, index=idx)
    p = mn.path_pairs(path, T("2024-03-15"), 4000.0, unit=7)
    assert p["next"].tolist() == list(idx[1:]) and p["iv1"].tolist() == [21.0, 19.0]
    assert (p["unit"] == 7).all()


# --- statistics and bootstrap ------------------------------------------------------------------


def synthetic(n, noise_sd, seed=0):
    """Forecast = real dynamics z minus today's mark error e_t; the error is gone tomorrow."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    e = rng.normal(scale=noise_sd, size=n + 1)
    dc = z + rng.normal(scale=2.0, size=n)
    dm = z + rng.normal(scale=0.5, size=n) + e[1:] - e[:-1]
    f = z - e[:-1]
    g = e[:-1] + rng.normal(scale=0.3, size=n)  # the gap carries today's mark error
    dates = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"date": dates, "unit": dates, "f_m": f, "dm": dm, "dc": dc, "g": g})


@pytest.mark.parametrize("noise_sd, expected", [(1.0, 0.5), (0.0, 1.0), (np.sqrt(3.0), 0.25)])
def test_r_recovers_known_noise_share(noise_sd, expected):
    # Cov(f, dc) = Var(z) = 1, Cov(f, dm) = Var(z) + Var(e) = 1 + noise_sd^2
    frame = synthetic(200_000, noise_sd)
    _, sums = mn.unit_sums(frame, "f_m")
    st = mn.statistics(sums.sum(axis=0))
    assert st["R"] == pytest.approx(expected, abs=0.02)
    assert st["beta_c"] == pytest.approx(1 / (1 + noise_sd**2), abs=0.02)
    assert st["beta_m"] == pytest.approx(1.0, abs=0.02)
    if noise_sd > 0:
        assert st["gap_m"] < -0.3 and abs(st["gap_c"]) < 0.05 and st["gap_f"] < -0.3


def test_bootstrap_interval_covers_true_r_and_reads():
    frame = synthetic(3000, 1.0, seed=3)
    _, sums = mn.unit_sums(frame, "f_m")
    res = mn.summarize(sums, mn.block_counts(len(sums), 10, n_boot=2000, seed=0))
    assert res["R"]["lo"] < 0.5 < res["R"]["hi"]
    assert res["beta_m"]["lo"] > 0
    assert mn.read_r(res["beta_m"], res["R"]).startswith("mixed")


def test_statistics_match_direct_formulas():
    rng = np.random.default_rng(1)
    frame = synthetic(500, 0.7, seed=1)
    frame["unit"] = rng.integers(0, 40, size=len(frame))  # several rows per unit
    _, sums = mn.unit_sums(frame, "f_m")
    st = mn.statistics(sums.sum(axis=0))
    f, m, c, g = (frame[k].to_numpy() for k in ("f_m", "dm", "dc", "g"))
    assert st["beta_m"] == pytest.approx(np.cov(f, m)[0, 1] / np.var(f, ddof=1))
    assert st["R"] == pytest.approx(np.cov(f, c)[0, 1] / np.cov(f, m)[0, 1])
    assert st["G_c"] == pytest.approx(1 - np.abs(c - f).mean() / np.abs(c).mean())
    assert st["cap_m"] == pytest.approx(np.mean(np.sign(f) * m))
    assert st["gap_m"] == pytest.approx(np.polyfit(g, m, 1)[0])
    fo = f - np.polyfit(g, f, 1)[0] * g
    assert st["R_orth"] == pytest.approx(np.cov(fo, c)[0, 1] / np.cov(fo, m)[0, 1])


def test_block_counts_match_monthly_bootstrap():
    x = np.random.default_rng(2).normal(size=37)
    counts = mn.block_counts(len(x), 3, n_boot=500, seed=0)
    assert (counts.sum(axis=1) == len(x)).all()
    np.testing.assert_allclose(counts @ x / len(x), block_bootstrap_means(x, 3, 500, 0))


def test_unit_sums_orders_units_by_first_date_and_skips_missing_forecast():
    frame = pd.DataFrame(
        {
            "date": [T("2024-01-03"), T("2024-01-02"), T("2024-01-04")],
            "unit": ["b", "a", "b"],
            "f_m": [1.0, 2.0, np.nan],
            "dm": [1.0, 1.0, 1.0],
            "dc": [0.0, 0.0, 0.0],
            "g": [0.0, 0.0, 0.0],
        }
    )
    units, sums = mn.unit_sums(frame, "f_m")
    assert units.tolist() == ["a", "b"]
    assert sums[:, mn.MOMENTS.index("n")].tolist() == [1.0, 1.0]


def test_drop_large():
    frame = pd.DataFrame({"dc": [1.0, 16.0, -2.0], "dm": [0.0, 0.0, -15.5]})
    kept, n = mn.drop_large(frame)
    assert n == 2 and len(kept) == 1


@pytest.mark.parametrize(
    "beta_m, r, label",
    [
        ({"lo": -0.1, "hi": 0.5}, {"lo": 0.6, "hi": 0.9}, "not interpretable"),
        ({"lo": 0.1, "hi": 0.5}, {"lo": 0.6, "hi": 0.9}, "mostly real dynamics"),
        ({"lo": 0.1, "hi": 0.5}, {"lo": 0.6, "hi": 1.2}, "mostly real dynamics; CI contains 1"),
        ({"lo": 0.1, "hi": 0.5}, {"lo": 0.1, "hi": 0.4}, "mostly mark noise"),
        ({"lo": 0.1, "hi": 0.5}, {"lo": 0.3, "hi": 0.7}, "mixed/indeterminate"),
    ],
)
def test_read_r(beta_m, r, label):
    assert mn.read_r(beta_m, r).startswith(label)
