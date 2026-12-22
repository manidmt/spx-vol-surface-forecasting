"""Forecasts of the size of tomorrow's change of the surface (pre-registered 2026-12-21).

``y_t = IV_t - IV_{t-1}`` at each grid point. A model gives a scale ``s_t``, its forecast of ``|y_t|``
from what is known at the close of ``t-1``. The predictive distribution of ``y_t`` is ``s_t`` times
the empirical distribution of the past out-of-sample ratios ``y / s`` (filtered historical
simulation), so it is always centred on persistence and only its width comes from the model.

The fitted scales are log-linear and minimise ``mean(log s + |y| / s)``, whose optimum is the
conditional mean of ``|y|`` (a gamma regression with log link, solved by Fisher scoring).
``ScaleNet`` adds a ConvLSTM correction to the log scale of a fitted linear model.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from volsurf.features import calendar_features, options_calendar_features
from volsurf.models.convlstm import SurfaceConvLSTM
from volsurf.protocol import refit_schedule

DECAYS = (0.5, 0.8, 0.94, 0.99)
EWMA_DECAY = 0.94
FLOOR = 0.01  # vol points added inside the logs (the grid is quoted to about 0.01)
LEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)
TAILS = np.array([0.01, 0.99])
CLIP = 8.0
ANNOUNCEMENTS = ("fomc", "nfp", "cpi")
SHRINKAGE = 50  # announcements: a coefficient seen n times is multiplied by n / (n + SHRINKAGE)


# ---------------------------------------------------------------------------------------------
# Inputs: row t holds only what is known at the close of t-1
# ---------------------------------------------------------------------------------------------


def ewma_abs(changes: pd.DataFrame, decay: float) -> pd.DataFrame:
    """Exponentially weighted mean of ``|y|`` up to and including each day (missing days skipped)."""
    return changes.abs().ewm(alpha=1 - decay, adjust=True, ignore_na=True).mean()


def own_inputs(surface: pd.DataFrame) -> np.ndarray:
    """``(days, points, 5)``: log EWMAs of ``|y|`` for each decay and log level, all at ``t-1``."""
    y = surface.diff()
    parts = [np.log(ewma_abs(y, d) + FLOOR) for d in DECAYS] + [np.log(surface.ffill())]
    return np.stack([p.shift(1).to_numpy() for p in parts], axis=2)


def market_inputs(prices: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Index return and range of ``t-1`` and the published calendar of day ``t``."""
    close = prices["PX_LAST"].reindex(index)
    ret = 100 * np.log(close / close.shift())
    spread = 100 * np.log(prices["PX_HIGH"] / prices["PX_LOW"]).reindex(index)
    calendar = options_calendar_features(index)
    out = pd.DataFrame(
        {
            "abs_ret": ret.abs(),
            "neg_ret": -ret.clip(upper=0),
            "log_range": np.log(spread + FLOOR),
            "gap_days": calendar["gap_days"],
            "monthly_expiry": calendar["next_monthly_expiry"],
            "month_end": calendar["next_month_end"],
            "month_start": calendar["next_month_start"],
        },
        index=index,
    )
    return out.shift(1)


def with_market(own: np.ndarray, market: pd.DataFrame) -> np.ndarray:
    """``own`` with the market columns repeated at every grid point."""
    m = np.repeat(market.to_numpy()[:, None, :], own.shape[1], axis=1)
    return np.concatenate([own, m], axis=2)


def announcement_flags(index: pd.DatetimeIndex, schedule: pd.DataFrame) -> pd.DataFrame:
    """Scheduled announcements due after session ``t-1`` and no later than ``t``, one 0/1 column each.

    Row ``t`` uses the schedule published at the close of ``t-1``; the first row is 0.
    """
    ahead = calendar_features(index, schedule)[[f"{name}_next" for name in ANNOUNCEMENTS]]
    return ahead.set_axis(list(ANNOUNCEMENTS), axis=1).shift(1).fillna(0.0)


def with_day_after(flags: pd.DataFrame) -> pd.DataFrame:
    """``flags`` and the flags of the previous session."""
    return flags.join(flags.shift(1).fillna(0.0).add_suffix("_after"))


# ---------------------------------------------------------------------------------------------
# Log-linear scale
# ---------------------------------------------------------------------------------------------


class LogLinearScale:
    """One log-linear scale per grid point; inputs are kept inside their training range."""

    def fit(self, X: np.ndarray, size: np.ndarray, iters: int = 50, tol: float = 1e-8) -> "LogLinearScale":
        """``X`` is ``(days, points, inputs)``, ``size`` is ``|y|`` (``(days, points)``, NaN skipped)."""
        ok = np.isfinite(X).all(axis=2) & np.isfinite(size)
        Xn = np.where(ok[:, :, None], X, np.nan)
        self.lo, self.hi = np.nanmin(Xn, axis=0), np.nanmax(Xn, axis=0)
        self.mu, sd = np.nanmean(Xn, axis=0), np.nanstd(Xn, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        D = np.where(ok[:, :, None], self._design(X), 0.0)
        a = np.where(ok, size, 0.0)
        n = ok.sum(axis=0)
        ridge = 1e-8 * n[:, None, None] * np.eye(D.shape[2])
        info = np.linalg.inv(np.einsum("tci,tcj->cij", D, D) + ridge)
        beta = np.zeros((D.shape[1], D.shape[2]))
        beta[:, 0] = np.log(a.sum(axis=0) / n)
        loss = self._loss(D, a, ok, beta)
        for _ in range(iters):
            eta = np.einsum("tci,ci->tc", D, beta)
            score = np.einsum("tci,tc->ci", D, np.where(ok, a * np.exp(-eta) - 1, 0.0))
            step = np.einsum("cij,cj->ci", info, score)
            for _ in range(30):  # halve the step of the points whose loss would rise
                new = self._loss(D, a, ok, beta + step)
                worse = ~(new <= loss + 1e-12)
                if not worse.any():
                    break
                step[worse] /= 2
            beta, gain = beta + step, np.max(loss - new)
            loss = new
            if gain < tol:
                break
        self.beta = beta
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = (np.clip(X, self.lo, self.hi) - self.mu) / self.sd
        return np.concatenate([np.ones((*Z.shape[:2], 1)), Z], axis=2)

    @staticmethod
    def _loss(D, a, ok, beta) -> np.ndarray:
        eta = np.einsum("tci,ci->tc", D, beta)
        return np.where(ok, eta + a * np.exp(-eta), 0.0).sum(axis=0) / ok.sum(axis=0)

    def log_scale(self, X: np.ndarray) -> np.ndarray:
        return np.einsum("tci,ci->tc", self._design(X), self.beta)


class AnnouncementEffect:
    """Shift of the log scale on announcement days, one coefficient per announcement and tenor.

    Second stage: fitted to the ratios ``|y| / s`` of a scale model by the same loss, pooling the
    moneyness points of a tenor, and shrunk towards zero by the number of announcements seen. The
    level of the other days is free in the fit and left out of the result: the predictive
    distribution is a multiple of past ratios, so a common factor changes nothing.
    """

    def __init__(self, n_tenors: int = 7, shrinkage: float = SHRINKAGE):
        self.n_tenors, self.shrinkage = n_tenors, shrinkage

    def fit(self, flags: np.ndarray, ratio: np.ndarray) -> "AnnouncementEffect":
        """``flags`` is ``(days, announcements)``; ``ratio`` is ``(days, points)``, tenor by tenor."""
        self.width = ratio.shape[1] // self.n_tenors
        pooled = ratio.reshape(len(ratio), self.n_tenors, self.width).transpose(0, 2, 1)
        pooled = pooled.reshape(-1, self.n_tenors)
        X = np.repeat(flags, self.width, axis=0)[:, None, :].repeat(self.n_tenors, axis=1)
        model = LogLinearScale().fit(X, pooled)
        seen = flags[np.isfinite(ratio).any(axis=1)].sum(axis=0)
        self.coef = model.beta[:, 1:] / model.sd * seen / (seen + self.shrinkage)
        return self

    def log_effect(self, flags: np.ndarray) -> np.ndarray:
        return np.repeat(flags @ self.coef.T, self.width, axis=1)


def walk_forward_scale(
    X: np.ndarray, changes: pd.DataFrame, test_start: pd.Timestamp, flags: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Scale of every test day, refitted on the first test day of each month on the days before it.

    ``flags`` (same rows as ``changes``) adds an ``AnnouncementEffect`` on top of the linear model.
    """
    size = changes.abs().to_numpy()
    out = pd.DataFrame(np.nan, index=changes.index[changes.index >= test_start], columns=changes.columns)
    for refit, days in refit_schedule(changes.index, test_start):
        k = changes.index.get_loc(refit)
        rows = slice(k, k + len(days))
        model = LogLinearScale().fit(X[:k], size[:k])
        log_scale = model.log_scale(X[rows])
        if flags is not None:
            D = flags.to_numpy(dtype=float)
            ratio = size[:k] * np.exp(-model.log_scale(X[:k]))
            log_scale = log_scale + AnnouncementEffect().fit(D[:k], ratio).log_effect(D[rows])
        out.loc[days] = np.exp(log_scale)
    return out


# ---------------------------------------------------------------------------------------------
# Network correction
# ---------------------------------------------------------------------------------------------


def grid_channels(surface: pd.DataFrame) -> np.ndarray:
    """``(days, 4, tenors, moneyness)``: standardised change, its size, log level and log EWMA.

    Row ``d`` uses data up to the close of ``d``; the change is divided by the EWMA of ``d-1``.
    """
    y = surface.diff()
    ewma = ewma_abs(y, EWMA_DECAY)
    z = (y / (ewma.shift(1) + FLOOR)).clip(-CLIP, CLIP).fillna(0.0)
    parts = [z, z.abs(), np.log(surface.ffill()), np.log(ewma + FLOOR)]
    n_tenors = surface.columns.get_level_values(0).nunique()
    return np.stack([p.to_numpy().reshape(len(surface), n_tenors, -1) for p in parts], axis=1)


class ScaleNet:
    """ConvLSTM correction to the log scale of ``LogLinearScale``, averaged over seeds.

    The head starts at zero and the untrained network competes in the early stopping, so a network
    that finds nothing returns the linear model. The linear offset used in training is fitted
    without the early-stopping days; the forecast adds the correction to the full refit.
    """

    def __init__(self, lookback=5, seeds=5, epochs=300, patience=30, batch=64, val_frac=0.15, device=None):
        self.lookback, self.seeds, self.epochs = lookback, seeds, epochs
        self.patience, self.batch, self.val_frac = patience, batch, val_frac
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _windows(self, channels: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        """Windows of the ``lookback`` days before each target row, ``(rows, 4, lookback, T, M)``."""
        idx = rows[:, None] - np.arange(self.lookback, 0, -1)
        W = (channels[idx] - self.mu) / self.sd
        W = np.clip(W, -CLIP, CLIP).transpose(0, 2, 1, 3, 4)
        return torch.tensor(W, dtype=torch.float32, device=self.device)

    def fit(self, channels: np.ndarray, X: np.ndarray, size: np.ndarray) -> "ScaleNet":
        """All arrays hold the days before the refit date only."""
        # a point without quotes yet has no level or EWMA: its days cannot enter a window
        known = np.isfinite(channels).all(axis=(1, 2, 3))
        usable = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(size).any(axis=1)
        usable[: self.lookback] = False
        for k in range(1, self.lookback + 1):
            usable[k:] &= known[:-k]
        rows = np.flatnonzero(usable)
        n_val = max(int(self.val_frac * len(rows)), 20)
        cut = rows[-n_val]
        self.linear = LogLinearScale().fit(X, size)
        offset = LogLinearScale().fit(X[:cut], size[:cut]).log_scale(X[rows])
        seen = channels[:cut][known[:cut]]
        self.mu = seen.mean(axis=(0, 2, 3), keepdims=True)[0]
        self.sd = seen.std(axis=(0, 2, 3), keepdims=True)[0]
        W = self._windows(channels, rows)
        off = torch.tensor(offset, dtype=torch.float32, device=self.device)
        a = torch.tensor(size[rows], dtype=torch.float32, device=self.device)
        self.nets, self.log = [], []
        for seed in range(self.seeds):
            self.nets.append(self._train(W, off, a, n_val, seed, channels.shape[2:]))
        return self

    @staticmethod
    def _loss(eta: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        ok = torch.isfinite(a)
        eta, a = eta[ok], a[ok]
        return (eta + a * torch.exp(-eta)).mean()

    def _train(self, W, off, a, n_val: int, seed: int, grid: tuple[int, int]) -> nn.Module:
        torch.manual_seed(seed)
        net = SurfaceConvLSTM(*grid, hidden_channels=16, kernel_size=3, in_channels=W.shape[1]).to(
            self.device
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        n = len(W) - n_val

        def validation() -> float:
            with torch.no_grad():
                return self._loss(off[n:] + net(W[n:]), a[n:]).item()

        start = best = validation()
        if not np.isfinite(start):
            raise ValueError("the linear model has no finite validation loss")
        state, wait = {k: v.clone() for k, v in net.state_dict().items()}, 0
        for epoch in range(self.epochs):  # noqa: B007 (the last epoch is logged)
            for b in torch.randperm(n, device=self.device).split(self.batch):
                opt.zero_grad()
                self._loss(off[b] + net(W[b]), a[b]).backward()
                opt.step()
            val = validation()
            if val < best:
                best, state, wait = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(state)
        self.log.append({"epochs": epoch, "val_linear": start, "val_net": best})
        return net

    def log_scale(self, channels: np.ndarray, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Log scale of the target ``rows``; ``channels`` is only read before each of them."""
        W = self._windows(channels, rows)
        with torch.no_grad():
            correction = torch.stack([net(W) for net in self.nets]).mean(dim=0).cpu().numpy()
        return self.linear.log_scale(X[rows]) + correction


def walk_forward_net(
    surface: pd.DataFrame, X: np.ndarray, start: pd.Timestamp, end: pd.Timestamp, **net_args
) -> tuple[pd.DataFrame, list[dict]]:
    """Network scales for test days in ``[start, end)``; every refit is independent of the others."""
    surface = surface[surface.index < end]
    channels, size = grid_channels(surface), surface.diff().abs().to_numpy()
    parts, log = [], []
    for refit, days in refit_schedule(surface.index, start):
        k = surface.index.get_loc(refit)
        net = ScaleNet(**net_args).fit(channels[:k], X[:k], size[:k])
        rows = np.arange(k, k + len(days))
        parts.append(pd.DataFrame(np.exp(net.log_scale(channels, X, rows)), days, surface.columns))
        log += [{"refit": str(refit.date()), "seed": s, **e} for s, e in enumerate(net.log)]
    return pd.concat(parts), log


# ---------------------------------------------------------------------------------------------
# Predictive distribution and scores
# ---------------------------------------------------------------------------------------------


def filtered_quantiles(
    changes: np.ndarray, scale: np.ndarray, first: int, levels: np.ndarray, window: int | None = None
) -> np.ndarray:
    """``(days, points, levels)`` quantiles of day ``i >= first`` from the ratios of days before ``i``.

    ``window`` limits the ratios to the last ``window`` days. Rows before ``first`` are NaN. The
    inputs must be finite.
    """
    ratio = changes / scale
    out = np.full((*changes.shape, len(levels)), np.nan)
    for i in range(first, len(changes)):
        past = np.sort(ratio[max(0, i - window) if window else 0 : i], axis=0)
        h = levels * (len(past) - 1)
        low = np.floor(h).astype(int)
        high = np.minimum(low + 1, len(past) - 1)
        q = past[low] + (h - low)[:, None] * (past[high] - past[low])
        out[i] = (q * scale[i]).T
    return out


def pinball(changes: np.ndarray, quantiles: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Pinball loss ``(days, points, levels)``."""
    u = changes[..., None] - quantiles
    return np.maximum(levels * u, (levels - 1) * u)


def crps(changes: np.ndarray, quantiles: np.ndarray, levels: np.ndarray = LEVELS) -> np.ndarray:
    """Quantile approximation of the CRPS, ``(days, points)``: twice the mean pinball loss."""
    return 2 * pinball(changes, quantiles, levels).mean(axis=-1)
