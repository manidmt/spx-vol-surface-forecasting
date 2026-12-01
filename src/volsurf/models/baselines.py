"""Baseline forecasters: persistence, rolling AR(1) with Huber loss, and ex ante roll-down.

All baselines accept and ignore exogenous inputs (``exog``).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from volsurf.models.base import Forecaster

# Calendar-day maturities matching the Bloomberg OVDV tenor grid.
TENOR_DAYS: dict[str, float] = {
    "30DAY": 30.0,
    "60DAY": 60.0,
    "3MTH": 91.25,
    "6MTH": 182.5,
    "12MTH": 365.0,
    "18MTH": 547.5,
    "24MTH": 730.0,
}


class Persistence(Forecaster):
    """Tomorrow's surface equals today's: the predicted change is zero."""

    name = "persistence"

    def fit(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> None:
        """Nothing to fit."""

    def predict_change(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> np.ndarray:
        """Zero change at every grid point."""
        return np.zeros(history.shape[1])


class AR1Huber(Forecaster):
    """Per-column AR(1) on daily changes, fitted by Huber robust regression.

    ``window`` is the number of most recent (d[t-1], d[t]) pairs used at each refit
    (all of them if fewer are available); ``None`` means an expanding window.
    """

    def __init__(self, window: int | None = 252) -> None:
        super().__init__()
        self.window = window
        self.name = "ar1_expanding_huber" if window is None else f"ar1_rolling{window}_huber"
        self.params: np.ndarray | None = None  # (n_points, 2): intercept, slope

    def fit(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> None:
        """Estimate intercept and slope for every column from the changes in ``history``."""
        d = history.diff()
        params = np.full((history.shape[1], 2), np.nan)
        for i in range(history.shape[1]):
            s = d.iloc[:, i]
            pairs = pd.concat([s, s.shift(1)], axis=1, keys=["y", "x"]).dropna()
            if self.window is not None:
                pairs = pairs.iloc[-self.window :]
            if len(pairs) < 3:
                continue
            y = pairs["y"].to_numpy(dtype=float)
            x = pairs["x"].to_numpy(dtype=float)
            if np.isclose(x, x[0], rtol=1e-12, atol=1e-12).all():
                med = float(np.median(y))
                if np.isclose(y, med, rtol=1e-12, atol=1e-12).all() or np.median(np.abs(y - med)) == 0.0:
                    intercept = med
                else:
                    intercept = float(
                        sm.RLM(y, np.ones((len(y), 1)), M=sm.robust.norms.HuberT()).fit().params[0]
                    )
                params[i] = [intercept, 0.0]
            else:
                fit = sm.RLM(
                    pairs["y"], sm.add_constant(pairs["x"], has_constant="add"), M=sm.robust.norms.HuberT()
                ).fit()
                params[i] = fit.params.to_numpy()
        self.params = params
        self.fit_log.append({"n_history": len(history)})

    def predict_change(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> np.ndarray:
        """``c + b * d_last`` with ``d_last = history[-1] - history[-2]`` (NaN if undefined)."""
        if self.params is None:
            raise RuntimeError("fit must be called before predict_change")
        d_last = history.iloc[-1].to_numpy(dtype=float) - history.iloc[-2].to_numpy(dtype=float)
        return self.params[:, 0] + self.params[:, 1] * d_last


class _RollDownBase(Forecaster):
    """Shared calendar-gap and tenor-grid machinery for ex ante total-variance roll-down baselines.

    Assumed spot path, smile slope and curvature (sticky-strike vs. sticky-delta)
    -----------------------------------------------------------------------------
    The surface is quoted on fixed relative moneyness ``m = K / S`` (log-moneyness ``k = ln m``).
    When the underlying spot moves by ``Delta ln S_t`` between sessions ``t-1`` and ``t``:

    - **Sticky-delta (sticky-moneyness)** holds implied volatility fixed along relative moneyness
      ``m`` (up to the ``O(h / (2T))`` drift in Black-Scholes ``d1`` from rolling maturity by ``h``),
      so a spot move contributes zero smile shift at fixed ``m``.
    - **Sticky-strike** holds implied volatility fixed at contractual strike ``K``, so the fixed-``m``
      grid point ``K_t = m S_t`` samples the prior smile at shifted log-moneyness
      ``k' = ln m + Delta ln S_t``. Expanding in ``k`` around ``k_0 = ln m`` gives
      ``sigma_t(T, m) ~= sigma_roll(T, m) + (d sigma / d k) * Delta ln S_t
      + 0.5 * (d^2 sigma / d k^2) * (Delta ln S_t)^2``. For equity index smiles, negative slope
      (skew ``d sigma / d k < 0``) raises fixed-``m`` vol on spot drops, and positive curvature
      (convexity ``d^2 sigma / d k^2 > 0``) adds vol on large moves in either direction.

    Because realized ``S_t`` is unknown at the close of ``t-1``, both ex ante roll-down baselines
    assume a flat expected spot path ``E[S_t | F_{t-1}] = S_{t-1}`` (``Delta ln S_hat_t = 0``).
    Under a zero expected spot move, both the first-order slope term and the second-order curvature
    term vanish, so sticky-strike and sticky-delta coincide on the ex ante forecast and reduce to
    pure maturity roll-down along fixed ``m`` using only prior-session IV and the known calendar-day
    gap ``h`` to the next scheduled session. Separating sticky-strike from sticky-delta requires
    either an explicit non-zero ex ante spot-path forecast or ex post conditioning on realized spot.
    """

    uses_forecast_date = True

    def fit(self, history: pd.DataFrame, exog: pd.DataFrame | None = None) -> None:
        """Nothing to fit: deterministic ex ante roll-down from prior IV and session gap."""

    @staticmethod
    def _gap_days(history: pd.DataFrame, forecast_date: pd.Timestamp | None) -> float:
        if len(history) < 1:
            raise ValueError("history must contain at least one row")
        prev_date = pd.Timestamp(history.index[-1])
        target_date = prev_date + pd.offsets.BDay() if forecast_date is None else pd.Timestamp(forecast_date)
        h = float((target_date - prev_date) / pd.Timedelta(days=1))
        if h <= 0.0:
            raise ValueError(
                f"forecast_date ({target_date.date()}) must be strictly after last history date "
                f"({prev_date.date()})"
            )
        return h

    @staticmethod
    def _extract_grid(history: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(history.columns, pd.MultiIndex) or history.columns.nlevels != 2:
            raise ValueError("roll-down baselines require a 2-level (tenor, moneyness) MultiIndex")
        names = history.columns.names
        tenor_level: str | int = "tenor" if "tenor" in names else 0
        mny_level: str | int = "moneyness" if "moneyness" in names else (1 if tenor_level == 0 else 0)
        raw_tenors = history.columns.get_level_values(tenor_level)
        unique_tenors = list(dict.fromkeys(raw_tenors))
        unknown = [t for t in unique_tenors if t not in TENOR_DAYS]
        if unknown:
            raise ValueError(f"unknown tenor(s) {unknown!r}; expected subset of {tuple(TENOR_DAYS)}")
        tenors_sorted = sorted(unique_tenors, key=TENOR_DAYS.__getitem__)
        maturities = np.array([TENOR_DAYS[t] for t in tenors_sorted], dtype=float)
        grid = history.iloc[-1].unstack(level=mny_level).loc[tenors_sorted]
        sigma = grid.to_numpy(dtype=float)
        tenor_pos = {t: i for i, t in enumerate(tenors_sorted)}
        mny_pos = {m: j for j, m in enumerate(grid.columns)}
        t_idx = np.fromiter((tenor_pos[t] for t in raw_tenors), dtype=int, count=len(raw_tenors))
        raw_mny = history.columns.get_level_values(mny_level)
        m_idx = np.fromiter((mny_pos[m] for m in raw_mny), dtype=int, count=len(raw_mny))
        return sigma, maturities, t_idx, m_idx

    def _roll_levels(self, sigma: np.ndarray, maturities: np.ndarray, h: float) -> np.ndarray:
        raise NotImplementedError

    def predict_change(
        self,
        history: pd.DataFrame,
        exog: pd.DataFrame | None = None,
        *,
        forecast_date: pd.Timestamp | None = None,
    ) -> np.ndarray:
        """Forecast ``sigma_hat[t] - sigma[t-1]`` from ``history.iloc[-1]`` and calendar gap ``h``."""
        h = self._gap_days(history, forecast_date)
        sigma, maturities, t_idx, m_idx = self._extract_grid(history)
        pred_sigma = self._roll_levels(sigma, maturities, h)
        return (pred_sigma - sigma)[t_idx, m_idx]


class TotalVarianceRollDown(_RollDownBase):
    """Ex ante constant-maturity total-variance roll-down with flat long-end IV extension.

    For each moneyness ``m`` and tenor ``T_j`` (with ``W(T) = sigma_{t-1}(T, m)^2 * T``):

    - Interior tenors (``j < J - 1``): linearly interpolate total variance at ``T_j + h`` between
      ``T_j`` and ``T_{j+1}``:
      ``W(T_j + h) = W(T_j) + (W(T_{j+1}) - W(T_j)) * h / (T_{j+1} - T_j)``,
      ``sigma_hat_t(T_j, m) = sqrt(max(W(T_j + h), 0) / (T_j + h))``.
    - Longest tenor (``j = J - 1``, 24MTH): flat implied-volatility extension beyond ``T_{J-1}``,
      so ``sigma_hat_t(T_{J-1}, m) = sigma_{t-1}(T_{J-1}, m)`` (zero predicted change).
    """

    name = "rolldown_total_var"

    def _roll_levels(self, sigma: np.ndarray, maturities: np.ndarray, h: float) -> np.ndarray:
        total_var = (sigma**2) * maturities[:, None]
        pred = sigma.copy()
        if len(maturities) > 1:
            dt = np.diff(maturities)[:, None]
            w_interp = total_var[:-1] + (total_var[1:] - total_var[:-1]) * (h / dt)
            pred[:-1] = np.sqrt(np.maximum(w_interp, 0.0) / (maturities[:-1, None] + h))
        return pred


class ForwardVarianceRollDown(_RollDownBase):
    """Ex ante forward-variance roll-down subtracting elapsed short-end variance.

    Preserves the prior forward-variance curve over ``[h, T_j + h]`` for every tenor ``T_j`` and
    moneyness ``m`` (with ``W(T) = sigma_{t-1}(T, m)^2 * T``):

    - Marginal total-variance slope ``dW_j = (W(T_{j+1}) - W(T_j)) / (T_{j+1} - T_j)`` for
      ``j < J - 1``, and flat IV extension ``dW_{J-1} = sigma_{t-1}(T_{J-1}, m)^2`` at the long end.
    - Elapsed short-end variance over ``[0, h]`` using flat short-end IV from the shortest tenor
      (``30DAY`` on the standard grid): ``W(h) = sigma_{t-1}(T_0, m)^2 * h``.
    - Rolled total variance floored at zero (preserving NaNs):
      ``W_fwd(T_j) = max(W(T_j) + (dW_j - sigma_{t-1}(T_0, m)^2) * h, 0)``,
      ``sigma_hat_t(T_j, m) = sqrt(W_fwd(T_j) / T_j)``.
    """

    name = "rolldown_forward_var"

    def _roll_levels(self, sigma: np.ndarray, maturities: np.ndarray, h: float) -> np.ndarray:
        total_var = (sigma**2) * maturities[:, None]
        deriv = np.empty_like(total_var)
        if len(maturities) > 1:
            dt = np.diff(maturities)[:, None]
            deriv[:-1] = (total_var[1:] - total_var[:-1]) / dt
        deriv[-1] = sigma[-1] ** 2
        short_var = sigma[0:1] ** 2
        w_fwd = np.maximum(total_var + (deriv - short_var) * h, 0.0)
        return np.sqrt(w_fwd / maturities[:, None])
