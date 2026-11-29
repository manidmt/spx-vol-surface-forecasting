"""The regime gate of the Torch trainer."""

import numpy as np
import pandas as pd
import pytest
import torch
from leakage import assert_no_leakage, leakage_dates

from volsurf.models.cnn import SurfaceCNN, make_cnn
from volsurf.models.convlstm import SurfaceConvLSTM, make_convlstm
from volsurf.models.torch_base import GATE_STATE, RegimeGate, regime_state

TEST_START = pd.Timestamp("2020-06-01")


def tiny(make=make_cnn, **kwargs):
    params = dict(seeds=2, epochs=3, patience=2, device="cpu", deterministic=True, gate_experts=3)
    if make is make_cnn:
        params["channels"] = 4
    else:
        params["hidden_channels"] = 4
    return make("gated", **{**params, **kwargs})


@pytest.fixture
def surface(synthetic_surface) -> pd.DataFrame:
    return synthetic_surface + 50.0  # positive levels, so the log state is defined


def test_regime_state_values_and_no_lookahead(surface):
    levels = surface.ffill().to_numpy()
    state = regime_state(levels, surface.columns, window=5)
    assert state.shape == (len(surface), len(GATE_STATE)) and state.dtype == np.float32
    assert not np.isfinite(state[:5, 2]).any() and np.isfinite(state[5:300]).all()
    atm30, atm12 = surface[("30DAY", 100.0)].to_numpy(), surface[("12MTH", 100.0)].to_numpy()
    i = 100
    np.testing.assert_allclose(state[i, 0], np.log(atm30[i]), rtol=1e-6)
    np.testing.assert_allclose(state[i, 1], np.log(atm30[i] / atm12[i]), rtol=1e-5)
    np.testing.assert_allclose(state[i, 2], np.log(np.abs(np.diff(atm30[i - 5 : i + 1])).mean()), rtol=1e-5)
    changed = levels.copy()
    changed[i + 1 :] += np.random.default_rng(0).normal(size=changed[i + 1 :].shape)
    np.testing.assert_array_equal(regime_state(changed, surface.columns, 5)[: i + 1], state[: i + 1])


@pytest.mark.parametrize("net", [SurfaceCNN(7, 9, channels=4), SurfaceConvLSTM(7, 9, hidden_channels=4)])
def test_untrained_gate_is_the_network(net):
    torch.manual_seed(0)
    for p in net.head.parameters():
        torch.nn.init.normal_(p)  # a non-trivial head
    gated = RegimeGate(net, 3, 3)
    x, s = torch.randn(4, 2, 5, 7, 9), torch.randn(4, 3)
    torch.testing.assert_close(gated(x, s), net(x))
    assert torch.allclose(gated.weights(s).sum(dim=1), torch.ones(4))


def test_constant_state_is_a_single_head():
    torch.manual_seed(0)
    net = SurfaceCNN(7, 9, channels=4)
    gated = RegimeGate(net, 3, 3)
    for p in gated.experts.parameters():
        torch.nn.init.normal_(p)
    x, s = torch.randn(4, 2, 5, 7, 9), torch.zeros(4, 3)
    g = gated.weights(s)[0]
    head = torch.nn.Conv2d(4, 1, 1)
    with torch.no_grad():
        head.weight.copy_(
            net.head.weight + (g[:, None, None, None] * gated.experts.weight).sum(0, keepdim=True)
        )
        head.bias.copy_(net.head.bias + (g * gated.experts.bias).sum().reshape(1))
        torch.testing.assert_close(gated(x, s), head(net.features(x)).flatten(1))


def test_gate_rejects_other_heads():
    with pytest.raises(ValueError, match="1x1 conv head"):
        RegimeGate(SurfaceCNN(7, 9, head="dense"), 3, 3)
    with pytest.raises(ValueError, match="conv head"):
        make_cnn("x", head="dense", gate_experts=3)


@pytest.mark.parametrize("make", [make_cnn, make_convlstm])
def test_gated_fit_and_predict(surface, make):
    history = surface.iloc[:200]
    base = tiny(make, gate_experts=0)
    base.fit(history)
    model = tiny(make)
    model.fit(history)
    log = model.fit_log[0]
    assert base.fit_log[0]["n_pairs"] == 200 - 5 - 1  # windows from row 5, no target on the last row
    assert log["n_pairs"] == 200 - 21 - 1  # the 21-day state starts at row 21
    assert np.array(log["gate_mean"]).shape == (2, 3)
    np.testing.assert_allclose(np.array(log["gate_mean"]).sum(axis=1), 1.0, rtol=1e-5)
    change = model.predict_change(history)
    assert change.shape == (63,) and np.isfinite(change).all()


def test_constant_gate_ignores_the_state(surface, monkeypatch):
    history = surface.iloc[:200]
    model = tiny(gate_constant=True)
    model.fit(history)
    states = []
    scale = model._scale_state
    monkeypatch.setattr(model, "_scale_state", lambda S: states.append(scale(S)) or states[-1])
    model.predict_change(history)
    assert torch.all(states[0] == 0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"gate_experts": 1}, "at least 2"),
        ({"gate_experts": True}, "at least 2"),
        ({"gate_experts": 0, "gate_constant": True}, "require gate_experts"),
        ({"gate_experts": 0, "gate_window": 10}, "require gate_experts"),
        ({"gate_window": 1}, "gate_window"),
        ({"n_exog": 2}, "exogenous"),
    ],
)
def test_gate_settings_are_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        tiny(**kwargs)


def test_gate_rejects_pooled_surfaces(surface):
    history = surface.iloc[:200]
    stacked = pd.concat([history, history + 1], axis=1, keys=["a", "b"], names=["surface"])
    with pytest.raises(ValueError, match="gate"):
        tiny().fit(stacked)


def test_gated_cnn_no_leakage(surface):
    surface = surface.loc[:"2020-08-31"]
    assert_no_leakage(lambda: tiny(seeds=1), surface, TEST_START, leakage_dates(surface, TEST_START))


@pytest.mark.parametrize("model", ["cnn_conv_head", "convlstm"])
@pytest.mark.parametrize("variant", ["gate", "gate_const"])
def test_gate_configs_change_only_the_gate(model, variant):
    """The gate configs keep the frozen long-sample model and only add the gate."""
    import tomllib
    from pathlib import Path

    configs = Path(__file__).resolve().parents[1] / "configs"
    long = tomllib.loads((configs / "long" / f"{model}.toml").read_text())
    gated = tomllib.loads((configs / "gate" / f"{model}_{variant}.toml").read_text())
    assert gated.pop("name") == f"{model}_{variant}" and long.pop("name") == f"{model}_long"
    extra = {"gate_experts": 3} | ({"gate_constant": True} if variant == "gate_const" else {})
    assert {k: gated["params"].pop(k) for k in extra} == extra
    assert gated == long
