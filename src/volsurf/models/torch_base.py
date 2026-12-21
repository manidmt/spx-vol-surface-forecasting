"""Shared trainer for neural forecasters (port of the training loop in notebook 05).

The surface enters the networks as a window of the last ``lookback`` days with two channels,
the daily change and the level. PyTorch uses a *channels-first* layout, so one sample is
``(channels, time, tenor, moneyness)`` and a batch is ``(batch, 2, lookback, n_tenors,
n_moneyness)``; Keras' default is channels-last, ``(batch, time, tenor, moneyness, channels)``.

Optional exogenous inputs (``n_exog > 0``) enter through ``ExogBranch``: a linear map of the
scaled exogenous row of the window's last day, added to the network's output.

With ``gate_experts = K > 0`` the network's 1x1 head gets ``K`` extra zero-initialised heads
(experts) on the same feature map, mixed by a softmax gate that sees only the regime state of the
surface at the close (``regime_state``): see ``RegimeGate``.

A history may also stack several surfaces on the same grid under a leading ``surface`` column
level (see ``split_surfaces``). The trainer then pools them: one set of networks is fitted on the
pairs of every surface, each scaled with its own statistics, and every surface is forecast.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from torch import nn

from volsurf.data import grid_shape
from volsurf.dataset import flat_wing_mask
from volsurf.models.base import Forecaster


def split_surfaces(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """The surfaces stacked in ``frame``, in column order; ``[frame]`` for a single surface.

    A stacked frame has three column levels, ``surface``, ``tenor`` and ``moneyness``, with every
    surface on the same grid and its columns contiguous. ``ValueError`` otherwise.
    """
    if frame.columns.nlevels != 3:
        return [frame]
    if frame.columns.names[0] != "surface":
        raise ValueError(f"a stacked surface needs a leading 'surface' level, got {frame.columns.names}")
    names = list(frame.columns.get_level_values("surface").unique())
    blocks = [frame.xs(name, axis=1, level="surface") for name in names]
    if any(not block.columns.equals(blocks[0].columns) for block in blocks):
        raise ValueError("every stacked surface must have the same grid")
    if not pd.concat(blocks, axis=1, keys=names).columns.equals(frame.columns):
        raise ValueError("the columns of each stacked surface must be contiguous")
    return blocks


GATE_STATE = ("log_atm_30d", "log_atm_30d_over_12m", "log_atm_30d_activity")


def regime_state(levels: np.ndarray, columns: pd.Index, window: int = 21) -> np.ndarray:
    """Regime state at the close of every row, from that row and the earlier ones only.

    ``levels`` is ``(T, n_points)`` in the order of ``columns`` (tenor, moneyness). Returns float32
    ``(T, 3)``: the log of the 30-day ATM level, the log of its ratio to the 12-month ATM level
    (the slope of the term structure) and the log of the mean absolute daily change of the 30-day
    ATM over the last ``window`` days (how much the surface is moving; the ex-ante state of
    ``volsurf.diagnostics``). Rows without ``window`` earlier changes, or with a zero level or
    activity, are not finite.
    """
    levels = np.asarray(levels, dtype=float)
    atm30 = levels[:, columns.get_loc(("30DAY", 100.0))]
    atm12 = levels[:, columns.get_loc(("12MTH", 100.0))]
    change = np.abs(np.diff(atm30, prepend=np.nan))
    activity = pd.Series(change).rolling(window, min_periods=window).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        state = np.column_stack([np.log(atm30), np.log(atm30 / atm12), np.log(activity)])
    return state.astype(np.float32)


def _check_memory(memory) -> tuple[int, ...]:
    """``memory`` as a tuple of integers of at least 2, else ``ValueError``."""
    memory = tuple(memory)
    if any(not isinstance(m, int) or isinstance(m, bool) or m < 2 for m in memory):
        raise ValueError(f"memory must be a list of integers of at least 2 days, got {list(memory)}")
    return memory


def memory_rows(lookback: int, memory=()) -> int:
    """Days of history the last window needs: ``lookback`` plus the day before, or the memory span."""
    memory = _check_memory(memory)
    return lookback + max([1, *(m - 1 for m in memory)])


def make_windows(levels: np.ndarray, lookback: int, memory=()) -> np.ndarray:
    """Stack the last ``lookback`` days of every date as a multi-channel window.

    ``levels`` has shape ``(T, n_tenors, n_moneyness)``. Returns float32
    ``(T, 2 + len(memory), lookback, n_tenors, n_moneyness)``: row ``i`` holds days
    ``i-lookback+1 … i``, channel 0 is the daily change and channel 1 the level. Rows
    ``< lookback`` are NaN (the first change of the window needs the day before it).

    Each ``m`` in ``memory`` adds a channel: at every day of the window, the level minus the
    mean of the levels of the ``m`` days ending at that day (past only). In rows whose window
    start has fewer than ``m - 1`` earlier days that channel is partly NaN, so fitting drops them.
    """
    memory = _check_memory(memory)
    levels = np.asarray(levels, dtype=float)
    change = np.full_like(levels, np.nan)
    change[1:] = levels[1:] - levels[:-1]
    deviations = []
    for m in memory:
        deviation = np.full_like(levels, np.nan)
        csum = np.cumsum(levels, axis=0)
        trailing = csum[m - 1 :].copy()
        trailing[1:] -= csum[:-m]
        deviation[m - 1 :] = levels[m - 1 :] - trailing / m
        deviations.append(deviation)
    X = np.full((len(levels), 2 + len(memory), lookback, *levels.shape[1:]), np.nan, dtype=np.float32)
    for i in range(lookback, len(levels)):
        X[i, 0] = change[i - lookback + 1 : i + 1]
        X[i, 1] = levels[i - lookback + 1 : i + 1]
        for k, deviation in enumerate(deviations):
            X[i, 2 + k] = deviation[i - lookback + 1 : i + 1]
    return X


class ExogBranch(nn.Module):
    """Wrap a surface network: ``forward(x, z) = net(x) + linear(z)``.

    ``z`` is ``(batch, n_exog)`` scaled exogenous inputs; ``linear`` maps them to the
    ``n_points`` scaled changes and starts at zero, so the untrained wrapper forecasts exactly
    what ``net`` does (persistence for the zero-initialised heads). In Keras this would be a
    functional model with two inputs, ``Add()([net(x), Dense(n_points, kernel_initializer="zeros",
    bias_initializer="zeros")(z)])``; in PyTorch a module can simply take two arguments.
    """

    def __init__(self, net: nn.Module, n_exog: int, n_points: int) -> None:
        super().__init__()
        self.net = net  # assigning a Module as an attribute registers its weights (≈ a nested layer)
        self.linear = nn.Linear(n_exog, n_points)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Map windows ``x`` and exogenous rows ``z`` to ``(batch, n_points)`` scaled changes."""
        return self.net(x) + self.linear(z)


class RegimeGate(nn.Module):
    """Wrap a surface network with a 1x1 head: ``K`` residual expert heads mixed by a regime gate.

    ``forward(x, s) = head(h) + sum_k g_k(s) * expert_k(h)``, where ``h = net.features(x)`` is the
    network's feature map, ``expert_k`` are 1x1 convolutions like the head, starting at zero (so the
    untrained wrapper forecasts what ``net`` does), and ``g(s) = softmax(gate(s))`` weights them
    by the scaled regime state ``s`` (``(batch, n_state)``). The gate is the only place where the
    state enters: it changes how the surface's own features map to the forecast, it does not add
    to the forecast directly. Its default random initialisation breaks the symmetry between the
    zero experts. With a constant state the mixture is a single 1x1 head (the same function class
    as ``net``), which makes a constant-state twin the control for the regime information.
    """

    def __init__(self, net: nn.Module, n_state: int, experts: int) -> None:
        super().__init__()
        head = getattr(net, "head", None)
        if not (hasattr(net, "features") and isinstance(head, nn.Conv2d) and head.kernel_size == (1, 1)):
            raise ValueError("the regime gate needs a network with features() and a 1x1 conv head")
        self.net = net
        self.experts = nn.Conv2d(head.in_channels, experts, 1)
        nn.init.zeros_(self.experts.weight)
        nn.init.zeros_(self.experts.bias)
        self.gate = nn.Linear(n_state, experts)

    def weights(self, s: torch.Tensor) -> torch.Tensor:
        """Gate weights ``(batch, experts)``, summing to one."""
        return torch.softmax(self.gate(s), dim=1)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Map windows ``x`` and regime states ``s`` to ``(batch, n_points)`` scaled changes."""
        h = self.net.features(x)
        expert_out = self.experts(h).flatten(2)  # (batch, experts, n_points)
        return self.net.head(h).flatten(1) + (self.weights(s).unsqueeze(2) * expert_out).sum(dim=1)


@contextmanager
def _deterministic(enabled: bool) -> Iterator[None]:
    """Turn on PyTorch's deterministic algorithms inside the block and restore the old setting."""
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


class TorchForecaster(Forecaster):
    """Forecaster that trains ``seeds`` copies of a network and averages their forecasts.

    ``net_factory(n_tenors, n_moneyness)`` must return a fresh ``nn.Module`` mapping a batch of
    scaled windows ``(batch, 2, lookback, n_tenors, n_moneyness)`` to scaled changes
    ``(batch, n_tenors * n_moneyness)``. Training follows notebook 05: Huber loss, AdamW,
    shuffled minibatches, early stopping on the last ``val_frac`` of the training rows (at
    least 20) with the best weights restored.

    ``device=None`` picks CUDA when available. ``deterministic=True`` switches on
    ``torch.use_deterministic_algorithms`` during ``fit`` and ``predict_change`` (on CUDA this
    also needs the environment variable ``CUBLAS_WORKSPACE_CONFIG=:4096:8``).

    ``n_exog > 0`` wraps every network in ``ExogBranch``: ``fit`` and ``predict_change`` then
    require an ``exog`` panel with ``n_exog`` columns and the same dates as ``history``. The
    exogenous row of day ``i`` goes with the window ending at ``i``. Rows with non-finite
    inputs are dropped from fitting and produce NaN forecasts. ``exog_scaling="standard"``
    uses the mean and standard deviation of the usable fitting rows. ``"robust"`` uses
    the median and IQR / 1.349, falling back to the standard deviation for a zero IQR.
    A zero standard deviation is replaced by 1. ``exog_clip`` optionally bounds scaled
    inputs symmetrically during fitting and prediction.

    ``exog_l2`` penalises the squared Frobenius norm of the branch weight matrix in the
    training loss. A list selects the penalty per refit by seed 0's plain Huber validation
    loss, favouring the larger penalty in a tie. The fit log records the selected penalty,
    seed 0's validation losses in candidate order (one entry for a scalar), and the final
    branch weight norm for each seed. Exogenous settings require ``n_exog > 0`` when they
    differ from their defaults.

    A stacked history (``split_surfaces``) pools its surfaces: each surface has its own scaling
    statistics (fitted on its usable pairs) and its own early-stopping split (its last
    ``val_frac`` of pairs, at least 20), and the networks train on the union of the training
    splits, with no indicator of which surface a pair comes from. ``predict_change`` then
    forecasts every surface, in column order. Pooling cannot be combined with exogenous inputs.

    ``gate_experts = K`` (0 for none, else at least 2) wraps every network in ``RegimeGate`` with
    ``K`` experts; the regime state (``regime_state`` with ``gate_window`` days) of the window's last
    day is standardised with the mean and standard deviation of the usable fitting rows, which
    also drop rows without a finite state. ``gate_constant=True`` feeds the gate zeros instead
    (the control). The fit log records each seed's mean gate weights on its training rows. The
    gate cannot be combined with exogenous inputs or pooled surfaces.

    Seed ``k`` (``0 <= k < seeds``) initialises and shuffles with ``torch.manual_seed(seed_offset +
    k)``, so ``seed_offset`` gives an independent set of seeds. ``train_window`` (rows) restricts
    every refit to the pairs whose window ends in the last ``train_window`` rows of the history
    (a rolling training window, scaling statistics included); ``None`` keeps them all.

    Every scaling statistic (input and target scales, exogenous and regime-state centres and scales)
    is fitted on the rows that the networks are optimised on, leaving out the early-stopping split
    (``scale_rows="training"``). ``scale_rows="all"`` reproduces the earlier trainer, which also
    used the early-stopping split; it is kept only to reproduce runs made before the change.

    ``skip_flat_targets=True`` leaves out of the loss, the early stopping and the target scale every
    grid point whose change is not observed on both days: flat-extrapolated at either end
    (``flat_wing_mask``) or missing. A day then trains the network with the points it does have,
    instead of being dropped when one is missing. The inputs do not change.
    """

    def __init__(
        self,
        name: str,
        net_factory: Callable[[int, int], nn.Module],
        lookback: int = 5,
        seeds: int = 5,
        epochs: int = 300,
        patience: int = 30,
        batch: int = 64,
        val_frac: float = 0.15,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        huber_delta: float = 1.0,
        device: str | None = None,
        deterministic: bool = False,
        n_exog: int = 0,
        exog_scaling: str = "standard",
        exog_clip: float | None = None,
        exog_l2: list[float] | float = 0.0,
        memory: list[int] | tuple[int, ...] = (),
        seed_offset: int = 0,
        train_window: int | None = None,
        gate_experts: int = 0,
        gate_constant: bool = False,
        gate_window: int = 21,
        scale_rows: str = "training",
        skip_flat_targets: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.net_factory = net_factory
        self.lookback = lookback
        self.seeds = seeds
        self.epochs = epochs
        self.patience = patience
        self.batch = batch
        self.val_frac = val_frac
        self.lr = lr
        self.weight_decay = weight_decay
        self.huber_delta = huber_delta
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.deterministic = deterministic
        self.n_exog = n_exog
        if exog_scaling not in ("standard", "robust"):
            raise ValueError("exog_scaling must be 'standard' or 'robust'")
        if exog_clip is not None and not exog_clip > 0:
            raise ValueError("exog_clip must be positive")
        penalties = exog_l2 if isinstance(exog_l2, list) else [exog_l2]
        if not penalties or any(not np.isfinite(value) or value < 0 for value in penalties):
            raise ValueError("exog_l2 must contain one or more finite, non-negative penalties")
        if not n_exog and (exog_scaling != "standard" or exog_clip is not None or exog_l2 != 0.0):
            raise ValueError("non-default exog_* settings require n_exog > 0")
        self.exog_scaling = exog_scaling
        self.exog_clip = exog_clip
        self.exog_l2 = exog_l2
        self.memory = _check_memory(memory)
        if isinstance(seed_offset, bool) or not isinstance(seed_offset, int) or seed_offset < 0:
            raise ValueError("seed_offset must be a non-negative integer")
        if train_window is not None and (
            isinstance(train_window, bool) or not isinstance(train_window, int) or train_window < 1
        ):
            raise ValueError("train_window must be a positive integer or None")
        self.seed_offset = seed_offset
        self.train_window = train_window
        valid_experts = isinstance(gate_experts, int) and not isinstance(gate_experts, bool)
        if not valid_experts or gate_experts == 1 or gate_experts < 0:
            raise ValueError("gate_experts must be 0 (no gate) or an integer of at least 2")
        if isinstance(gate_window, bool) or not isinstance(gate_window, int) or gate_window < 2:
            raise ValueError("gate_window must be an integer of at least 2")
        if not gate_experts and (gate_constant or gate_window != 21):
            raise ValueError("non-default gate_* settings require gate_experts > 0")
        if gate_experts and n_exog:
            raise ValueError("the regime gate cannot be combined with exogenous inputs")
        if scale_rows not in ("training", "all"):
            raise ValueError("scale_rows must be 'training' or 'all'")
        self.scale_rows = scale_rows
        self.skip_flat_targets = skip_flat_targets
        self.gate_experts = gate_experts
        self.gate_constant = gate_constant
        self.gate_window = gate_window
        self.mu_s: np.ndarray | None = None  # regime-state centre and scale (gate_experts > 0 only)
        self.sd_s: np.ndarray | None = None
        self.nets: list[nn.Module] = []
        # scaling statistics, fitted on the training rows at each refit
        self.sd_change: np.float32 | None = None
        self.mu_level: np.float32 | None = None
        self.sd_level: np.float32 | None = None
        self.sd_y: np.ndarray | None = None
        self.sd_memory: np.ndarray | None = None  # one scale per memory channel
        # per-surface statistics (one entry per stacked surface); the attributes above are the first's
        self.stats: list[dict] = []
        self.mu_z: np.ndarray | None = None  # exogenous centre and scale (n_exog > 0 only)
        self.sd_z: np.ndarray | None = None

    def fit(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> None:
        """Train ``seeds`` networks on every complete (window, next-day change) pair in ``history``.

        Inputs are windows of the forward-filled surface (filling only uses the past); targets
        are the raw next-day changes, so rows whose target involves a NaN print are dropped.
        The last row has no next day inside ``history`` and drops out the same way. With
        exogenous inputs, rows with a non-finite exogenous value are dropped too.

        Raises ``ValueError`` (naming the refit by the last date of ``history``) before any
        network is built if the usable pairs cannot fill both a training and a validation
        split, or if a scaling statistic is zero, e.g. a grid point that never moves.
        """
        refit = f"refit on history ending {history.index[-1].date()}" if len(history) else "refit"
        self._check_exog(history, exog)
        blocks = split_surfaces(history)
        if len(blocks) > 1 and (self.n_exog or self.gate_experts):
            raise ValueError(
                f"{self.name}: pooled surfaces cannot be combined with exogenous inputs or a gate"
            )
        with _deterministic(self.deterministic):
            n_tenors, n_moneyness = grid_shape(blocks[0])
            pairs, self.stats = [], []
            for block in blocks:
                levels = block.ffill().to_numpy(dtype=float).reshape(len(block), n_tenors, n_moneyness)
                X = make_windows(levels, self.lookback, self.memory)
                Y = block.diff().shift(-1).to_numpy(dtype=np.float32, copy=True)
                if self.skip_flat_targets:
                    flat = flat_wing_mask(block).to_numpy()
                    Y[:-1][flat[:-1] | flat[1:]] = np.nan
                    has_target = np.isfinite(Y).any(axis=1)
                else:
                    has_target = np.isfinite(Y).all(axis=1)
                ok = np.isfinite(X).all(axis=(1, 2, 3, 4)) & has_target
                if self.n_exog:
                    Z = exog.to_numpy(dtype=np.float32)
                    ok &= np.isfinite(Z).all(axis=1)
                if self.gate_experts:
                    S = regime_state(levels.reshape(len(block), -1), block.columns, self.gate_window)
                    ok &= np.isfinite(S).all(axis=1)
                if self.train_window is not None:
                    ok[: max(len(ok) - self.train_window, 0)] = False
                Xtr, Ytr = X[ok], Y[ok]
                n_val = self._n_val(len(Xtr))
                if len(Xtr) - n_val < 2:  # a scale needs at least two training pairs
                    raise ValueError(
                        f"{self.name}: {refit}: {len(Xtr)} usable training pairs (lookback {self.lookback}) "
                        f"cannot fill a training split and a validation split of {n_val}"
                    )
                # rows the scaling statistics are fitted on: the optimisation split by default
                fit_rows = slice(None, -n_val) if self.scale_rows == "training" else slice(None)
                stats = self._fit_stats(Xtr[fit_rows], Ytr[fit_rows], block.columns, refit)
                self.stats.append(stats)
                scaled = (self._scale_array(Xtr, stats), Ytr / stats["sd_y"])
                pairs.append((*scaled, n_val))
                Ztr = Z[ok] if self.n_exog else None  # single surface only
                Str = S[ok] if self.gate_experts else None
            first = self.stats[0]
            self.sd_change, self.mu_level = first["sd_change"], first["mu_level"]
            self.sd_level, self.sd_y, self.sd_memory = first["sd_level"], first["sd_y"], first["sd_memory"]

            # training splits of every surface first, then their validation splits
            def stack(arrays: list[np.ndarray]) -> torch.Tensor:
                head = [a[:-n] for a, (_, _, n) in zip(arrays, pairs, strict=True)]
                tail = [a[-n:] for a, (_, _, n) in zip(arrays, pairs, strict=True)]
                return torch.tensor(np.concatenate(head + tail), device=self.device)

            inputs = [stack([x for x, _, _ in pairs])]
            Y_scaled = stack([y for _, y, _ in pairs])
            n_val = sum(n for _, _, n in pairs)
            if self.n_exog:
                Zfit = Ztr[fit_rows]  # single surface: ``fit_rows`` is its slice
                self.sd_z = Zfit.std(axis=0)
                if self.exog_scaling == "robust":
                    self.mu_z = np.median(Zfit, axis=0)
                    q25, q75 = np.percentile(Zfit, [25, 75], axis=0)
                    robust_scale = ((q75 - q25) / 1.349).astype(Zfit.dtype)
                    self.sd_z = np.where(robust_scale > 0, robust_scale, self.sd_z)
                else:
                    self.mu_z = Zfit.mean(axis=0)
                self.sd_z[self.sd_z == 0] = 1.0  # a constant column, e.g. no event in the window
                inputs.append(self._scale_exog(Ztr))
            if self.gate_experts:
                self.mu_s, self.sd_s = Str[fit_rows].mean(axis=0), Str[fit_rows].std(axis=0)
                self.sd_s[self.sd_s == 0] = 1.0
                inputs.append(self._scale_state(Str))
            self.nets, epochs = [], []
            penalties = self.exog_l2 if isinstance(self.exog_l2, list) else [self.exog_l2]
            chosen = penalties[0]
            val_losses = []
            for seed in range(self.seeds):
                if seed == 0:
                    best_key = (np.inf, 0.0)
                    for penalty in penalties:
                        candidate, candidate_epoch, val = self._train(
                            inputs, Y_scaled, seed, n_tenors, n_moneyness, penalty, n_val
                        )
                        val_losses.append(val)
                        key = (val, -penalty)
                        if key < best_key:
                            best_key = key
                            net, last_epoch, chosen = candidate, candidate_epoch, penalty
                        del candidate
                else:
                    net, last_epoch, _ = self._train(
                        inputs, Y_scaled, seed, n_tenors, n_moneyness, chosen, n_val
                    )
                self.nets.append(net)
                epochs.append(last_epoch)
            log = {"refit": history.index[-1], "epochs": epochs, "n_pairs": len(Y_scaled)}
            if len(blocks) > 1:
                log["n_pairs_by_surface"] = [len(y) for _, y, _ in pairs]
            if self.gate_experts:
                with torch.no_grad():
                    log["gate_mean"] = [net.weights(inputs[1]).mean(dim=0).tolist() for net in self.nets]
            if self.n_exog:
                log.update(
                    exog_l2=chosen,
                    exog_val_loss=val_losses,
                    exog_weight_norm=[net.linear.weight.detach().norm().item() for net in self.nets],
                )
        self.fit_log.append(log)

    def predict_change(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> np.ndarray:
        """Mean forecast of the seed networks from the window (and exogenous row) of the last day.

        For a stacked history, the forecasts of every surface, concatenated in column order.
        """
        if not self.nets:
            raise RuntimeError("fit must be called before predict_change")
        self._check_exog(history, exog)
        blocks = split_surfaces(history)
        if len(blocks) != len(self.stats):
            raise ValueError(f"{self.name}: fitted on {len(self.stats)} surfaces, got {len(blocks)}")
        with _deterministic(self.deterministic):
            n_tenors, n_moneyness = grid_shape(blocks[0])
            forecasts = []
            # lookback changes need one extra day; memory channels and the gate need their own span
            rows = memory_rows(self.lookback, self.memory)
            if self.gate_experts:
                rows = max(rows, self.gate_window + 1)
            for block, stats in zip(blocks, self.stats, strict=True):
                recent = block.ffill().iloc[-rows:]
                levels = recent.to_numpy(dtype=float).reshape(len(recent), n_tenors, n_moneyness)
                window = self._scale_array(make_windows(levels, self.lookback, self.memory)[-1:], stats)
                inputs = [torch.tensor(window, device=self.device)]
                if self.gate_experts:
                    flat = levels.reshape(len(recent), -1)
                    inputs.append(self._scale_state(regime_state(flat, block.columns, self.gate_window)[-1:]))
                if self.n_exog:
                    Z = exog.iloc[-1:].to_numpy(dtype=np.float32)
                    if self.exog_clip is not None and not np.isfinite(Z).all():
                        return np.full(n_tenors * n_moneyness, np.nan, dtype=np.float32)
                    inputs.append(self._scale_exog(Z))
                # torch.no_grad() ≈ model.predict: no gradients are recorded
                with torch.no_grad():
                    out = [net(*inputs).cpu().numpy() * stats["sd_y"] for net in self.nets]
                forecasts.append(np.mean(out, axis=0)[0])
        return np.concatenate(forecasts)

    def _check_exog(self, history: pd.DataFrame, exog: pd.DataFrame | None) -> None:
        """``ValueError`` unless ``exog`` matches ``n_exog`` (columns) and ``history`` (dates)."""
        if exog is None:
            if self.n_exog:
                raise ValueError(f"{self.name}: n_exog={self.n_exog} but no exog was given")
            return
        if exog.shape[1] != self.n_exog:
            raise ValueError(f"{self.name}: n_exog={self.n_exog} but exog has {exog.shape[1]} columns")
        if not exog.index.equals(history.index):
            raise ValueError(f"{self.name}: exog must have the same dates as history")

    def _scale_exog(self, Z: np.ndarray) -> torch.Tensor:
        """Scale and optionally clip exogenous rows, then return them on the device."""
        scaled = (Z - self.mu_z) / self.sd_z
        if self.exog_clip is not None:
            scaled = np.clip(scaled, -self.exog_clip, self.exog_clip)
        return torch.tensor(scaled, device=self.device)

    def _scale_state(self, S: np.ndarray) -> torch.Tensor:
        """Standardised regime states on the device; zeros for the constant-gate control."""
        scaled = np.zeros_like(S) if self.gate_constant else (S - self.mu_s) / self.sd_s
        return torch.tensor(scaled, device=self.device)

    def _n_val(self, n_pairs: int) -> int:
        """Size of the early-stopping split: the last ``val_frac`` of the pairs, at least 20."""
        return max(int(self.val_frac * n_pairs), 20)

    def _fit_stats(self, Xtr: np.ndarray, Ytr: np.ndarray, columns: pd.Index, refit: str) -> dict:
        """Scaling statistics of one surface's training pairs; ``ValueError`` if one is zero."""
        # each target point by its own std (short tenors move about four times more than long ones)
        stats = {
            "sd_change": Xtr[:, 0].std(),
            "mu_level": Xtr[:, 1].mean(),
            "sd_level": Xtr[:, 1].std(),
            "sd_y": np.nanstd(Ytr, axis=0) if self.skip_flat_targets else Ytr.std(axis=0),
            "sd_memory": Xtr[:, 2:].std(axis=(0, 2, 3, 4)),
        }
        flat = ~(stats["sd_y"] > 0)
        if flat.any():
            raise ValueError(
                f"{self.name}: {refit}: the target change has zero standard deviation "
                f"at {list(columns[flat])}"
            )
        if not (stats["sd_memory"] > 0).all():
            raise ValueError(f"{self.name}: {refit}: a memory channel has zero standard deviation")
        if not (stats["sd_change"] > 0 and stats["sd_level"] > 0):
            raise ValueError(
                f"{self.name}: {refit}: zero standard deviation of the input changes "
                f"({stats['sd_change']}) or levels ({stats['sd_level']})"
            )
        return stats

    def _scale_array(self, X: np.ndarray, stats: dict) -> np.ndarray:
        """Change and memory channels divided by their std, level standardised."""
        X = X.copy()
        X[:, 0] /= stats["sd_change"]
        X[:, 1] = (X[:, 1] - stats["mu_level"]) / stats["sd_level"]
        for k, sd in enumerate(stats["sd_memory"]):
            X[:, 2 + k] /= sd
        return X

    def _scale(self, X: np.ndarray) -> torch.Tensor:
        """``X`` scaled with the first surface's statistics, on the device."""
        return torch.tensor(self._scale_array(X, self.stats[0]), device=self.device)

    def _loss(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Mean Huber loss, over the finite targets only when ``skip_flat_targets`` is set."""
        huber = nn.HuberLoss(delta=self.huber_delta)
        if not self.skip_flat_targets:
            return huber

        def masked(forecast: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            known = torch.isfinite(target)
            return huber(forecast[known], target[known])

        return masked

    def _train(
        self,
        inputs: list[torch.Tensor],
        Y: torch.Tensor,
        seed: int,
        n_tenors: int,
        n_moneyness: int,
        exog_l2: float,
        n_val: int | None = None,
    ) -> tuple[nn.Module, int, float]:
        """Train one seed and return its best network, last epoch and best plain Huber loss.

        ``inputs`` holds the scaled windows and, with exogenous inputs, the scaled exogenous rows,
        row-aligned with ``Y``; the network receives them as positional arguments. The last
        ``n_val`` rows (by default ``_n_val(len(Y))``) are the early-stopping split.
        """
        # PyTorch has no model.fit(): the loop below is what Keras' fit() does internally
        torch.manual_seed(self.seed_offset + seed)  # ≈ keras.utils.set_random_seed: init and shuffling
        n_val = self._n_val(len(Y)) if n_val is None else n_val
        train_inputs, val_inputs = [t[:-n_val] for t in inputs], [t[-n_val:] for t in inputs]
        Y_train, Y_val = Y[:-n_val], Y[-n_val:]
        net = self.net_factory(n_tenors, n_moneyness)
        if self.n_exog:
            net = ExogBranch(net, self.n_exog, n_tenors * n_moneyness)
        elif self.gate_experts:
            net = RegimeGate(net, len(GATE_STATE), self.gate_experts)
        net = net.to(self.device)  # .to(device) ≈ placing on GPU
        # ≈ model.compile(optimizer=AdamW(...), loss=Huber(delta))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = self._loss()
        # early stopping ≈ EarlyStopping(monitor="val_loss", patience, restore_best_weights=True)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(self.epochs):  # noqa: B007 (the last epoch is returned)
            net.train()  # ≈ training=True: layers such as dropout behave in training mode
            for b in torch.randperm(len(Y_train)).split(self.batch):  # shuffled minibatches
                opt.zero_grad()  # gradients accumulate in PyTorch, so reset them every step
                # net(*tensors) unpacks the list into positional arguments (windows[, exog])
                loss = loss_fn(net(*(t[b] for t in train_inputs)), Y_train[b])
                if exog_l2:
                    loss = loss + exog_l2 * net.linear.weight.square().sum()
                loss.backward()
                opt.step()  # apply the update ≈ optimizer.apply_gradients
            net.eval()  # ≈ training=False
            with torch.no_grad():
                val = loss_fn(net(*val_inputs), Y_val).item()
            if val < best:
                # state_dict() ≈ get_weights(); clone so later updates do not overwrite the copy
                best, best_state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError(f"{self.name}: validation loss was never finite (seed {seed})")
        net.load_state_dict(best_state)  # ≈ set_weights(best)
        net.eval()
        return net, epoch, best
