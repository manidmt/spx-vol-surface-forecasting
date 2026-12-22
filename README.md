# S&P 500 Implied Volatility Surface Forecasting

Master's thesis, Master in Quantitative Finance (IEB, Madrid).

The goal is to forecast the **next-day implied volatility surface of the S&P 500 (SPX)** from
information available at today's close. The current stage is a methodological review of what
neural networks can do on the surface, which is forecast directly on its grid; static no-arbitrage
constraints are left for a later stage. Forecasts are evaluated against the surface actually traded
the next day, tenor by tenor, and always relative to non-trivial baselines.

## Approach

1. **Data.** SPX implied volatility by tenor and moneyness, the underlying, and cross-asset and
   derivatives-market series (rates, credit, FX smiles, oil, sector ETF vols, macro releases),
   downloaded from a Bloomberg terminal.
2. **Representation.** The Bloomberg surface on a fixed grid (7 tenors × 9 moneyness levels),
   forecast as a whole by a single model rather than smile by smile.
3. **Models.** Targets in daily changes, walk-forward evaluation. Econometric baselines first,
   then neural networks (convolutional, LSTM), with exogenous inputs added by blocks.
4. **Evaluation.** MAE and RMSE by tenor and moneyness, Diebold-Mariano tests against the
   baselines, and an economic backtest of straddles and strangles with transaction costs.

Baselines: persistence (sticky strike / sticky moneyness), random walk in total variance and
autoregressive models on the surface factors.

## Current status

The first step was the **30-day smile** (9 moneyness points, 80-120 %) forecast one day ahead;
the second, the **full surface** (7 tenors × 9 moneyness levels).

| Notebook | Content |
|---|---|
| `01_eda_series.ipynb` | Exploratory analysis of the 30-day smile: stylised facts, bad-print detection, stationarity, distribution of daily changes, autocorrelation and PCA of smile changes |
| `02_baselines.ipynb` | Linear baselines on daily changes, walk-forward with monthly refits: per-strike AR(1) (expanding and 252-day windows, OLS and Huber), multivariate ridge using every strike as input, and a VAR(1) on three PCA factors |
| `03_cnn.ipynb` | Small 2D convolutional network over (days × moneyness) with change and level channels, Huber loss, early stopping and a 5-seed ensemble, same walk-forward protocol; ablations with the same network without nonlinearities and with a ridge on the same flattened input window |
| `04_surface_eda.ipynb` | Exploratory analysis of the full surface: bad-print detection across all tenors, volatility of daily changes by tenor and moneyness, correlation across tenors and PCA of surface changes |
| `05_surface_cnn.ipynb` | 3D convolutional network over (days × tenor × moneyness) forecasting the whole surface at once, with a shared 1×1 or a dense output head, against persistence and a per-point AR(1) |

Out-of-sample results on the 30-day smile (2021-01-04 to 2026-10-07, 1,440 days common to all
models, errors in volatility points averaged over the 9 moneyness levels):

| Model | MAE | RMSE | MAE vs persistence | R² OOS vs persistence |
|---|---|---|---|---|
| Persistence | 0.906 | 1.453 | — | — |
| AR(1), expanding window | 0.921 | 1.453 | +1.7 % | −0.000 |
| AR(1), 252-day window, Huber | 0.898 | 1.435 | −0.9 % | +0.024 |
| Ridge, 1 lag, 252-day window | 0.905 | 1.444 | −0.1 % | +0.012 |
| VAR(1) on PCA factors, 252-day window | 0.916 | 1.448 | +1.1 % | +0.007 |
| Ridge on the CNN input window (5 days, changes and levels) | 0.916 | 1.444 | +1.1 % | +0.012 |
| CNN, 5-day window | 0.889 | 1.423 | −1.9 % | +0.041 |
| CNN, 20-day window | 0.892 | 1.436 | −1.5 % | +0.023 |
| CNN, 20-day window, linear | 0.892 | 1.430 | −1.5 % | +0.031 |

No linear baseline beats persistence significantly: the best one (AR(1) with a 252-day window and
Huber loss) improves MAE by about 1 %, with Diebold-Mariano p-values of 0.06 (squared loss) and
0.08 (absolute loss). The CNN with a 5-day window is the first model to beat persistence at the
5 % level under absolute loss (Diebold-Mariano p = 0.02; p = 0.24 under squared loss), but it is not
significantly better than the best AR(1), and the same network without nonlinearities performs just
as well: the gain does not come from nonlinear structure. A ridge regression on exactly the same input window loses to
persistence (+1.1 % MAE) and to the linear CNN (Diebold-Mariano p < 0.001 under absolute loss), so
the gain comes from how the network is fitted (Huber loss, weights shared across strikes, early
stopping) rather than from its inputs.

Out-of-sample results on the full surface (same period, 1,444 days, errors averaged over the 63
grid points):

| Model | MAE | RMSE | MAE vs persistence | R² OOS vs persistence |
|---|---|---|---|---|
| Persistence | 0.460 | 0.828 | — | — |
| AR(1) per point, 252-day window, Huber | 0.457 | 0.822 | −0.6 % | +0.014 |
| 3D CNN, 5-day window, shared head | 0.455 | 0.824 | −1.1 % | +0.009 |
| 3D CNN, 5-day window, dense head | 0.455 | 0.823 | −1.1 % | +0.011 |

The CNN improves on persistence at every tenor, from −1.7 % at 30 days to −0.4 % at 24 months
(Diebold-Mariano p = 0.06 under absolute loss). Its gains concentrate on the short-dated downside
wings, while the AR(1) does better at long-dated at-the-money points, where it captures noise in
the Bloomberg surface that reverts the next day.

**Network re-run with scaling fitted on the optimisation split** (2026-12-01, audit fix; plan
written before the re-run). The trainer used to fit every scaling statistic (input, target,
exogenous and state scales) on all the training pairs of a refit, including the last 15 % used for
early stopping. That split lies before every forecast, so nothing leaked from the test period, but
the validation loss depended on statistics fitted on the validation rows. The statistics now come
from the optimisation rows only (`scale_rows = "training"`; `"all"` reproduces the old runs). All
54 neural runs and the ensembles were re-run with the same configs, seeds and data, and every
network number below comes from the re-run.
- **The change is about the size of the seed noise.** Against its first run, each network moves by
  +0.03 % of MAE on average and by at most 0.26 %. Six of the 60 runs differ at the 5 % level, all
  by less than 0.3 %.
- **The headline holds.** Long ConvLSTM on 2008-2026: −1.05 % against persistence (−1.17 % before),
  still Diebold-Mariano p < 0.001 after Holm.
- **Conclusions that changed**, by the pre-registered definition (a test crossing its threshold):
  - On 2008-2026 the long CNN now also beats persistence under Diebold-Mariano after Holm (p = 0.042;
    0.061 before).
  - On 2021-2026 the long CNN no longer does (Holm p = 0.052; 0.024 before). It still does under
    Clark-West.
  - The overnight/intraday split of the SPX return is no longer significant for the CNN under
    Clark-West (Holm p = 1.0; 0.04 before).
  - The credit block now makes the ConvLSTM significantly worse after Holm (p = 0.044; 0.053 before).
  - On the 5 % of days with the largest moves, the ConvLSTM with the rates block now gains slightly
    more than the ConvLSTM without inputs (2.9 % against 2.6 %).
- **Unchanged:** the pooled and gated networks still add nothing, and no exogenous block helps.

**Model round 1** (surface as the only input; models and hyperparameters fixed before any
result). Same 1,444 days; Diebold-Mariano against persistence, with p-values also Holm-adjusted
over the seven models compared:

| Model | MAE | RMSE | MAE vs persistence | R² OOS | DM p (abs.) | Holm p (abs.) | DM p (sq.) |
|---|---|---|---|---|---|---|---|
| Persistence | 0.4597 | 0.8277 | — | — | — | — | — |
| AR(1) per point, 252 days, Huber | 0.4571 | 0.8218 | −0.6 % | +0.014 | 0.215 | 0.430 | 0.224 |
| 3D CNN, shared head | 0.4549 | 0.8238 | −1.1 % | +0.010 | 0.071 | 0.284 | 0.585 |
| 3D CNN, dense head | 0.4547 | 0.8221 | −1.1 % | +0.014 | 0.113 | 0.340 | 0.548 |
| LSTM (1 layer, 64 units) | 0.4569 | 0.8251 | −0.6 % | +0.006 | 0.486 | 0.486 | 0.800 |
| ConvLSTM (16 channels, 3×3) | 0.4532 | 0.8173 | −1.4 % | +0.025 | 0.029 | 0.143 | 0.278 |
| Ensemble CNN + AR(1), equal weights | 0.4534 | 0.8179 | −1.4 % | +0.024 | 0.003 | 0.022 | 0.091 |
| Ensemble CNN + LSTM + ConvLSTM + AR(1) | 0.4523 | 0.8166 | −1.6 % | +0.027 | 0.005 | 0.027 | 0.146 |

The two ensembles are the first forecasts to beat persistence significantly after correcting for
multiple comparisons (absolute loss); under squared loss no model is significant. The ConvLSTM
is the best single network. The CNN + AR(1) ensemble was motivated by the earlier observation
that the two models win in different regions of the surface, an observation made on this same
test period; the four-model ensemble is free of that choice.

**Model round 2** (simple exogenous inputs already on disk): a *calendar* block (business days
to the next scheduled FOMC decision, CPI and payrolls release, and whether one falls before the next
session, from the schedule as it was known at each close, revisions included) and an *underlying*
block (SPX return, its negative part, 5- and 21-day realised volatility, daily range). Each block
enters the network through one zero-initialised linear layer added to its output. Same protocol,
1,445 days common to these runs; Holm adjustment over the six exogenous runs against persistence
and over the three variants of each network against that network:

| Model | MAE | MAE vs persistence | DM p vs persistence (abs.) | Holm p | DM p vs same network without inputs (abs.) |
|---|---|---|---|---|---|
| 3D CNN, shared head | 0.4548 | −1.1 % | 0.065 | — | — |
| + calendar | 0.4554 | −0.9 % | 0.107 | 0.213 | 0.686 (worse) |
| + underlying | 0.4543 | −1.2 % | 0.043 | 0.191 | 0.747 |
| + calendar + underlying | 0.4542 | −1.2 % | 0.032 | 0.190 | 0.720 |
| ConvLSTM | 0.4531 | −1.4 % | 0.026 | — | — |
| + calendar | 0.4547 | −1.1 % | 0.123 | 0.213 | 0.240 (worse) |
| + underlying | 0.4541 | −1.2 % | 0.054 | 0.191 | 0.468 (worse) |
| + calendar + underlying | 0.4542 | −1.2 % | 0.038 | 0.191 | 0.506 (worse) |

Neither block improves on the same network without it, and no model is significant under squared
loss. The underlying block shifts the gains from the short end to the long end of the surface
(−1.1 % at 24 months against −0.5 % for the CNN alone, but −1.3 % instead of −1.6 % at 30 days).
On the day of a scheduled payrolls release persistence errs more (MAE 0.57 against 0.44 on days
with no scheduled event) and every network does worse than persistence there (+0.4 % to +3.4 %
MAE, 69 days); the calendar block does not change this consistently.

**Model round 3a** (cross-asset inputs from the first Bloomberg download), same linear branch,
four blocks: *rates* (2- and 10-year Treasury and 10-year Bund changes, curve slope, change in the priced
fed funds path, SOFR minus effective fed funds, both published the next morning and lagged a
day), *credit* (IG and HY OAS changes, HYG implied vol), *cross-asset vol* (MOVE, OVX, EURUSD and
USDJPY one-month ATM vol, USDJPY risk reversal) and *sectors* (mean and dispersion of the implied
vols of the 11 SPDR sector ETFs, dispersion of their returns). Holm over the ten runs against
persistence and over the five variants of each network against that network (absolute loss):

| Inputs | CNN: MAE vs persistence | DM p vs CNN alone (Holm) | ConvLSTM: MAE vs persistence | DM p vs ConvLSTM alone (Holm) |
|---|---|---|---|---|
| none (round 1) | −1.1 % | — | −1.4 % | — |
| rates | +0.3 % | 0.002 (0.009), worse | +0.3 % | < 0.001 (0.001), worse |
| credit | −0.6 % | 0.268 (0.554) | −0.1 % | 0.022 (0.044), worse |
| cross-asset vol | −0.6 % | 0.185 (0.554) | −0.3 % | 0.003 (0.009), worse |
| sectors | −0.9 % | 0.502 (0.554) | −1.0 % | 0.230 (0.230) |
| all four | −0.0 % | 0.039 (0.155), worse | +0.5 % | 0.001 (0.005), worse |

No block helps and several make the networks significantly worse; none of the ten runs beats
persistence significantly. The damage is largest early in the test period and fades as the
training window grows (the ConvLSTM with rates loses 2.1 % against persistence in 2022 and gains
2.9 % in 2026), the pattern of a linear map fitted on a short history whose relations do not hold
in the next regime (2019-2020 for the first refits, then the 2022 hiking cycle). On the 5 % of
days with the largest moves of the 30-day ATM vol (73 days, persistence MAE 1.96 against 0.38 on
the rest) the ConvLSTM without exogenous inputs gains 2.6 %; only the rates variant gains more
(2.9 %), and the other blocks gain 0.5-1.8 %.

**Regularised exogenous branch** (a follow-up motivated by round 3a, so exploratory: it was
designed after seeing results on this test period). Two changes to the branch, fixed before the
runs:
- *robust*: inputs centred on the training median, scaled by IQR / 1.349 and clipped at ±3, so that
  the fat tails of 2020 neither shrink ordinary moves nor dominate the fit, and level inputs cannot
  extrapolate into ranges never seen in training;
- *ridge*: robust scaling plus an L2 penalty on the branch weights, its strength chosen at every
  refit on the early-stopping validation split from {0, 0.001, 0.01, 0.1, 1}; the largest value
  practically switches the branch off.

Blocks: *rates*, and *all* six blocks of rounds 2 and 3a. Holm over the eight runs against
persistence and over the four variants of each network against that network (absolute loss):

| Inputs | CNN: MAE vs persistence | DM p vs CNN alone (Holm) | ConvLSTM: MAE vs persistence | DM p vs ConvLSTM alone (Holm) |
|---|---|---|---|---|
| none (round 1) | −1.1 % | — | −1.4 % | — |
| rates, unregularised (round 3a) | +0.3 % | 0.002, worse | +0.3 % | < 0.001, worse |
| rates, robust | −0.0 % | 0.003 (0.010), worse | −0.2 % | < 0.001 (0.003), worse |
| rates, ridge | −0.9 % | 0.317 (0.950) | −1.1 % | 0.082 (0.170) |
| all, robust | −0.8 % | 0.528 (0.950) | −0.5 % | 0.057 (0.170) |
| all, ridge | −0.9 % | 0.428 (0.950) | −1.2 % | 0.107 (0.170) |

Robust scaling alone does not remove the damage of the rates block; the ridge penalty does (rates
with ridge against rates unregularised: −1.1 % MAE for the CNN and −1.4 % for the ConvLSTM,
p ≤ 0.002). The penalty brings the exogenous runs back to the level of the networks without them,
but not beyond: no variant beats its base network, and none beats persistence after the Holm
adjustment (best: the ConvLSTM with all blocks and ridge, −1.2 %, p = 0.077, Holm 0.61). The validation split mostly
chooses strong penalties (0.1 or 1) from 2021 to 2025, i.e. it largely switches the branch off,
and weak or no penalty in the 2026 refits. That is the expected pattern if the exogenous
relations need a long history, but nine refits are no evidence; it is a hypothesis for the
hold-out.

**Diagnostics, surface memory, option calendar and a factor model** (exploratory: designed after
the earlier rounds, fixed before its own runs; 1,444 days).

*Diagnostics on the saved forecasts* (`python -m volsurf.diagnose`), with tests suited to nested
models (Clark-West) and to state-dependent performance (Giacomini-White):
- Persistence is nested in every model, and under Clark-West every network beats it (CNN p = 0.008,
  ConvLSTM p = 0.005, one-sided), although Diebold-Mariano under absolute loss does not reach 5 % for
  the CNN. Detecting a 1 % MAE gain over persistence with 80 % power would take about
  3,900-4,700 days; the test period has 1,444.
- Against the same network without exogenous inputs the comparison is far less noisy: about
  300-2,700 days suffice for a 1 % gain. The regularised exogenous runs gain nothing there, so any
  gain they bring is below roughly 1 %.
- Their damage concentrates on calm days: in the lowest tercile of the trailing 21-day mean absolute
  change of the 30-day ATM vol (known before each forecast), the ridge variants lose 0.4-1.0 % to
  their base network (p 0.003-0.24, three of the four below 0.05), and they are neutral in the
  highest tercile.

*New runs.* Two extra input channels with the level minus its 22- and 66-day means (*memory*); a
deterministic option-market calendar for the next session (calendar-day gap, monthly and quarterly
SPX expiry, VIX settlement, days to expiry, turn of the month) and the SPX return split into its
overnight and intraday parts (*session*), both through the ridge branch; a ridge model on 5 PCA
factors of the changes with HAR terms (*factor*); and two combinations of saved forecasts. Holm over
the ten runs against persistence and over the nine comparisons with each run's twin (absolute loss;
Clark-West as the secondary test for nested pairs):

| Run | MAE vs persistence | DM p (Holm) | MAE vs twin | DM p vs twin (Holm) | CW p vs twin (Holm) |
|---|---|---|---|---|---|
| CNN + memory | −1.1 % | 0.092 (0.277) | −0.1 % | 0.792 (1.000) | 0.058 (0.404) |
| ConvLSTM + memory | −0.9 % | 0.199 (0.277) | +0.5 % | 0.128 (0.893) | 0.849 (1.000) |
| CNN + option calendar | −1.3 % | 0.048 (0.214) | −0.2 % | 0.442 (1.000) | < 0.001 (< 0.001) |
| ConvLSTM + option calendar | −1.4 % | 0.043 (0.214) | +0.0 % | 0.993 (1.000) | < 0.001 (0.002) |
| CNN + session | −1.0 % | 0.110 (0.277) | +0.1 % | 0.762 (1.000) | 0.318 (1.000) |
| ConvLSTM + session | −1.4 % | 0.024 (0.142) | +0.0 % | 0.990 (1.000) | 0.135 (0.810) |
| Factor model | +3.0 % | < 0.001 (< 0.001), worse | — | — | — |
| Factor model + all exogenous blocks | +4.6 % | < 0.001 (< 0.001), worse | +1.6 % | 0.004 (0.034), worse | 0.192 (0.959) |
| 0.5 persistence + 0.5 four-model ensemble | −1.1 % | < 0.001 (0.001) | +0.6 % | 0.063 (0.500) | 0.448 (1.000) |
| Six-model ensemble (four models + two ridge-exogenous networks) | −1.6 % | 0.006 (0.043) | +0.0 % | 0.698 (1.000) | 0.424 (1.000) |

Twins: the network without inputs; the factor model without exogenous inputs; the four-model
ensemble of round 1.

- No new input improves on its twin under the primary test. Under Clark-West the option calendar is
  significant for both networks: the population coefficients of the branch are not zero, but the
  gain does not survive estimation noise in MAE. (The session split was also significant for the CNN
  in the first runs, Holm p = 0.040, and is not after the re-run.) On the short end (30 days to
  3 months), where the calendar should act, the gain over the twin is at most −0.3 % (p 0.39). The
  validation split chooses the strongest penalty in about half the refits.
- Longer memory does not help: the ConvLSTM gets worse (+0.5 %, not significant).
- The factor model loses to persistence and to the AR(1). Its validation split always chose the
  largest penalty of the grid; rerun outside this round with a grid up to 10⁶, it chooses the largest
  penalty in 41 of 70 refits and ends at persistence (+0.2 %): the factor regressors carry no usable
  signal under this loss.
- Shrinking the ensemble halfway to persistence makes it more significant against persistence (lower
  variance of the loss differential) but loses 0.6 % of MAE; adding the two ridge-exogenous networks to
  the ensemble changes nothing.

**Long sample, 2005-2026** (pre-registered before its runs; the hold-out from 2026-10-08 untouched).
A second Bloomberg download extends the SPX surface back to 2005 (`python -m volsurf.dataset`,
surface `spx_v2`; identical to the first dataset from 2019). The 30-day 80 % point is set to NaN
when Bloomberg extrapolates it flat (an exact copy of the 90 % point: 334 days in 2005, 2013 and
2014); flat-extrapolated points elsewhere are kept and flagged. The four models of round 1 with the
same hyperparameters, now trained on an expanding window from 2005 and tested from 2008. One
walk-forward per model gives both windows: with an expanding window and monthly refits, its
2021-2026 forecasts are those of a run that starts testing in 2021. Holm over the three models
against persistence:

| Window | Model | MAE vs persistence | CW p (Holm) | DM p, abs. (Holm) | Days for 1 % at 80 % power |
|---|---|---|---|---|---|
| 2008-2026 (4,575 days) | AR(1) Huber, 252 days | −0.50 % | < 0.001 (< 0.001) | 0.071 (0.071) | 2,801 |
| | CNN | −0.88 % | < 0.001 (< 0.001) | 0.021 (0.042) | 5,158 |
| | ConvLSTM | **−1.05 %** | < 0.001 (< 0.001) | **< 0.001 (< 0.001)** | 2,258 |
| 2021-2026 (1,444 days) | AR(1) Huber, 252 days | −0.57 % | 0.003 (0.006) | 0.215 (0.215) | 2,387 |
| | CNN | −1.44 % | 0.010 (0.010) | 0.026 (0.052) | 4,739 |
| | ConvLSTM | −1.59 % | < 0.001 (0.002) | 0.002 (0.005) | 2,927 |

Persistence MAE: 0.549 over 2008-2026, 0.460 over 2021-2026 (as before).

- **With enough test days the ConvLSTM is more accurate than persistence**, not only better under
  the nested-model test: −1.0 % over 18.8 years, Diebold-Mariano p < 0.001 after Holm, with 4,575
  days against the 2,258 needed for a 1 % gain. The CNN is too, at the margin (DM p = 0.042 after
  Holm; 0.061 in the first runs). The AR(1) beats persistence under Clark-West only.
- The ConvLSTM also beats the AR(1) (−0.6 %, DM p = 0.050); the CNN does not (−0.4 %, p = 0.30), and
  the ConvLSTM against the CNN is −0.2 % (p = 0.48).
- More history helps the CNN on 2021-2026: −1.4 % against −1.1 % when trained from 2019 (−0.4 %
  between the two, DM p = 0.33, CW p = 0.009). The ConvLSTM barely changes (−1.6 % against −1.4 %).
  On 2021-2026 the long ConvLSTM is significant against persistence under Diebold-Mariano after Holm;
  the long CNN only under Clark-West (DM Holm p = 0.052).
- The gain is spread over the term structure (ConvLSTM: −1.6 % at 30 days to −0.6 % at 24 months),
  grows with the ex-ante vol state (ConvLSTM: −0.3 %, −0.9 % and −1.5 % by tercile) and is negative
  in few years (ConvLSTM: worse than persistence in 2009, 2010, 2013, 2014, 2016 and 2017, by at most
  0.8 %).
- Robust to leaving out 2008-2009 (from 2010: CNN −1.0 %, ConvLSTM −1.0 %, both DM p ≤ 0.005 after
  Holm) and to leaving out every day that touches a flat-extrapolated point (3,999 days: −0.9 % and
  −1.1 %, the ConvLSTM DM p < 0.001).
- It also holds on 2008-2020 alone (3,131 days), which does not overlap the 2021-2026 period on which
  the models were designed: ConvLSTM −0.85 % (DM p = 0.009 after Holm), CNN −0.67 % (p = 0.29).

*Roll-down baselines* (added after an external audit). Two ex-ante baselines move each
constant-maturity point along the previous close's term structure by the calendar-day gap to the
next session:
- *total variance*: interpolate the total variance at the rolled maturity;
- *forward variance*: also subtract the variance elapsed at the short end.

With no expected spot move, sticky-strike and sticky-delta give the same forecast, so these are the
sticky baselines of the plan (`models/baselines.py` explains why). Against persistence they change
MAE by:
- 2008-2026 (4,592 days): −0.15 % (DM p = 0.020) and +0.15 % (p = 0.19);
- 2021-2026: −0.38 % (p < 0.001) and +0.07 % (p = 0.70).

The networks also beat the better of the two (total variance) on 2008-2026: ConvLSTM −0.9 %
(DM p < 0.001), CNN −0.7 % (p = 0.044).

**Follow-ups on the long sample** (pre-registered while the long runs were still training).

*Other indices.* The same four models, unchanged, on the Nasdaq-100 (`ndx_v2`) and Russell 2000
(`rut_v2`) surfaces from the same download. Their grids are complete only from 2011, so the test
starts in 2013 (2011-2012 as the first training sample, as 2019-2020 was for the SPX). Holm over the
three models within each index:

| Index (days, persistence MAE) | AR(1): MAE vs pers., DM p (Holm) | CNN | ConvLSTM |
|---|---|---|---|
| SPX 2013-2026 (3,316, 0.48) | −0.6 %, 0.056 | −1.1 %, 0.019 | −1.1 %, < 0.001 |
| NDX 2013-2026 (2,937, 0.58) | −0.8 %, 0.011 | −1.3 %, < 0.001 | −1.0 %, < 0.001 |
| RUT 2013-2026 (3,456, 0.52) | −0.4 %, 0.18 | −1.0 %, 0.003 | −0.9 %, 0.003 |

- The gain of the networks replicates on both indices with hyperparameters chosen on the SPX:
  0.9-1.3 % of MAE, significant under Diebold-Mariano after Holm (and under Clark-West, p < 0.01).
  As on the SPX it is largest at 30 days and in the most volatile tercile.
- Under squared loss the AR(1) does better than the networks on NDX (R² OOS 0.055 against 0.025 and
  0.013): the networks are trained with a Huber loss and win on absolute errors.

*Seed noise.* The long CNN retrained with seeds 5-9 instead of 0-4: −1.0 % against persistence on
2008-2026 (−0.9 % with seeds 0-4) and −1.6 % on 2021-2026 (−1.5 %); the two runs differ by 0.17 %
(DM p = 0.11). The same check on the ConvLSTM: −1.1 % on 2008-2026 (−1.1 %, DM p < 0.001 against
persistence for both) and −1.6 % on 2021-2026 (−1.6 %); the two runs differ by 0.02 % (p = 0.68).
Run-to-run noise is at most about a sixth of the gain; averaging the two runs (10 seeds) gives −1.0 %
(CNN) and −1.1 % (ConvLSTM) on 2008-2026.

*Rolling 10-year window.* Training on the last 2,520 days instead of an expanding window (the two
coincide until 2015). On 2015-2026 (2,956 days) the rolling CNN is 0.5 % better than its expanding
twin (DM p = 0.10) and the rolling ConvLSTM 0.1 % worse (p = 0.54): no evidence that the oldest data
help or hurt.

**Linear twin of the surface CNN** (pre-registered; `scripts/linear_twin.py`). Does the CNN need its
non-linearity? The twin is the same CNN with the identity in place of its two GELU activations
(`activation = "identity"`): the same 3×3×3 receptive field, seeds, Huber loss, early stopping and
monthly refits, so the forecast becomes an affine function of the five-day input window. Primary test
on 2008-2026: Δ = (MAE twin − MAE CNN) / MAE persistence, with a 95 % moving-block bootstrap interval
(21-day blocks of whole dates, 10,000 resamples) against a ±0.3 % margin: equivalent if the interval
lies inside it, a difference if it lies wholly outside, indeterminate otherwise. The other two
windows are descriptive.

| Window (days) | CNN vs persistence | Linear twin vs persistence | Δ twin − CNN [95 % CI] | Verdict |
|---|---|---|---|---|
| 2008-2026 (4,592) | −0.88 % (DM p = 0.020) | −1.18 % (p < 0.001) | −0.30 % [−0.70; +0.09] | indeterminate |
| 2008-2020 (3,147) | −0.67 % (p = 0.14) | −1.09 % (p < 0.001) | −0.42 % [−0.92; +0.05] | indeterminate |
| 2021-2026, trained from 2019 (1,445) | −1.08 % (p = 0.065) | −0.46 % (p = 0.41) | +0.62 % [+0.02; +1.24] | indeterminate |

- **The primary test is indeterminate.** The interval rules out the non-linearity being worth 0.3 % or
  more on the long sample (upper bound +0.09 %), but not the linear twin being better by that much.
  For scale, the CNN retrained with seeds 5-9 differs from seeds 0-4 by −0.17 % [−0.40; +0.03] on the
  same measure.
- **With the long training sample a linear filter does as well as the networks**: −1.18 % against
  persistence, against −1.06 % for the ConvLSTM on the same days (difference 0.12 %, DM p = 0.47).
  The gain over persistence there is what a linear convolution over the surface, trained the same
  way, also gets.
- **With a short history the non-linearity helps.** In the runs trained from 2019, the twin loses
  0.6 % to the CNN (DM p = 0.061) and 1.0 % to the ConvLSTM (p = 0.006). On the same 2021-2026 days,
  the twins trained from 2005 tie (+0.04 % [−0.65; +0.71]), so what hurts the linear twin is the short
  history, not the period. These last two comparisons were not pre-registered.
- The ablation is of the CNN; it says nothing about the recurrence of the ConvLSTM.

**Forecast combination** (pre-registered; `volsurf.combine`, `scripts/combinations.py`). The saved
long-sample forecasts of the ConvLSTM, CNN, linear twin and AR(1) are combined without retraining
(`kind = "combination"`, `configs/long/comb_*.toml`). Four schemes:
- equal weights;
- `skill`: weights proportional to each model's positive skill over persistence;
- `winner`: the lowest-MAE model takes all;
- `skill_cell`: `skill` computed cell by cell, i.e. a model per region of the surface.

The weights are recomputed on the first test day of each month from the last 252 valid days before it,
so they use only past out-of-sample errors. The window starts in 2009 so that every scheme has a full
year of history. Primary tests use the same measure, interval and ±0.3 % margin as the linear twin, and
a material difference also needs DM (absolute loss) Holm p < 0.05 over the four tests.

| Test, 2009-2026 (4,322 days) | Δ challenger − base [95 % CI] | DM Holm p | Verdict |
|---|---|---|---|
| H1 equal weights vs ConvLSTM | −0.49 % [−0.74; −0.26] | < 0.001 | indeterminate |
| H2a `skill` vs equal weights | +0.22 % [+0.07; +0.39] | 0.012 | indeterminate |
| H2b `winner` vs equal weights | +0.66 % [+0.36; +0.98] | < 0.001 | worse |
| H2c `skill_cell` vs equal weights | +0.15 % [+0.03; +0.27] | 0.018 | equivalent |

| Against persistence | ConvLSTM | CNN | Linear twin | AR(1) | Equal | `skill` | `winner` | `skill_cell` |
|---|---|---|---|---|---|---|---|---|
| SPX 2009-2026 (4,322) | −0.92 % | −0.94 % | −1.26 % | −0.51 % | **−1.41 %** | −1.19 % | −0.75 % | −1.26 % |
| SPX 2009-2020 (2,878) | −0.64 % | −0.72 % | −1.21 % | −0.49 % | **−1.24 %** | −1.04 % | −0.52 % | −1.07 % |
| NDX 2014-2026 (2,668) | −1.13 % | −1.42 % | — | −0.82 % | **−1.76 %** | −1.59 % | −1.20 % | −1.65 % |
| RUT 2014-2026 (3,058) | −0.92 % | −1.06 % | — | −0.48 % | **−1.50 %** | −1.12 % | −0.55 % | −1.30 % |

- **Equal weights beat the ConvLSTM by about half a percent of persistence MAE** (DM p < 0.001), but the
  interval does not clear the 0.3 % margin, so the pre-registered verdict is indeterminate. Under the
  rule fixed in advance, the line closes: the combination does not join the hold-out. (The ConvLSTM
  scores −0.92 % here rather than the −1.05 % of 2008-2026 because 2008 is left out.)
- **Estimated weights do not beat equal weights.** This is the forecast-combination puzzle (Stock and
  Watson, 2004). `winner` is materially worse. `skill` is worse (Holm p = 0.012), but its interval
  straddles the margin, so the verdict is indeterminate. `skill_cell` is equivalent within the margin,
  although still slightly worse (the interval excludes zero). The skill weights move a lot from year to year. For example, the AR(1) gets 1 % in 2012
  and 75 % in 2017. The `winner` picks the linear twin in 41 % of the months, the CNN in 27 %, the
  ConvLSTM in 20 % and the AR(1) in 13 %.
- Cell by cell, the AR(1) gets more weight at long-dated at-the-money points and short upper wings: 0.31
  at 24 months 100 %, 0.39 at 60 days 110 %. This matches the earlier observation that it wins where
  noise reverts, but choosing a model per region adds nothing over averaging all of them.
- The ranking replicates on NDX and RUT, where equal weights are also the best forecast. Not
  pre-registered: on SPX the equal-weight combination is 0.15 % better than the linear twin alone.

**European surfaces: SX5E and DAX** (pre-registered; `scripts/euro_surfaces.py`). The same models,
hyperparameters and protocol on two new markets from the third Bloomberg download (`sx5e_v2`, `dax_v2`):
SX5E 2006-2026 (complete grid from 2010-10-19), DAX 2012-2026, test from 2015-01-01, combinations
from 2016. Same cleaning rules and detector threshold as the US surfaces (8 and 10 bad prints).

| Against persistence (MAE, DM Holm p) | AR(1) | CNN | Linear twin | ConvLSTM | Equal weights (4) |
|---|---|---|---|---|---|
| SX5E 2015-2026 (2,980; 0.55) | −0.63 %, 0.022 | −1.63 %, 0.001 | −1.19 %, 0.002 | −0.69 %, 0.048 | **−2.05 %, < 0.001** |
| DAX 2015-2026 (2,967; 0.56) | −0.60 %, 0.14 | −1.28 %, 0.14 | −1.18 %, 0.030 | −0.85 %, 0.14 | **−2.03 %, < 0.001** |

Clark-West p < 0.001 for every model. The combination is evaluated from 2016 (2,725 and 2,717 days).

- **The gain over persistence replicates out of market**, with hyperparameters chosen on the SPX. The
  equal-weight combination is again the best forecast and beats the ConvLSTM by 1.2 % (SX5E) and 1.1 %
  (DAX) of persistence MAE, with intervals entirely beyond the 0.3 % margin.
- **The European long tenors are dirtier.** Many one-day errors stay below the detector threshold:
  near-constant smiles at a level 3-15 points away from the neighbouring days, mostly at 12-24 months.
  Most of the gain sits there (CNN −3 to −6 % at 24 months, −1 % at 30 days).
- **Robustness to cleaning differs by market.**
  - *Suspect days removed.* This filter drops days that touch a suspect point: a detector score above 6,
    or a smile spanning less than 0.5 vol points. Without them, no single model is significant any more
    in either market. The combination still is: −1.45 % in the SX5E (2,522 days) and −1.25 % in the DAX
    (2,565 days).
  - *Flat wings removed.* Without days with flat-extrapolated points, the combination holds in the SX5E
    (−1.89 %, 2,547 days) but not in the DAX (−1.19 %, Holm p 0.13, 2,177 days). So the DAX gain is not
    robust to every cleaning.
  - *The suspect-day filter is for evaluation only.* It selects days with hindsight: the detector at t
    uses t+1. It does not identify Bloomberg errors and could not be used to trade.
  - *How much of the gain sits on excluded days* (SX5E / DAX): 56 % / 80 % for the CNN, 24 % / 46 % for
    the ConvLSTM and 42 % / 47 % for the combination. This fits a reversion of anomalous marks, but it
    does not show that errors explain most of each model's gain.
  - *Absolute size.* The combination's primary gain is about 0.011 vol points per node and day.
- **Not a wider margin than in the US.** On 2,355 dates common to the five markets (2016-2026), the
  ConvLSTM gains 1.33 % (SPX), 1.30 % (NDX), 1.02 % (RUT), 0.68 % (SX5E) and 0.80 % (DAX); the
  three-member combination (ConvLSTM, CNN, AR(1)) gains 1.57 %, 1.79 %, 1.58 %, 1.44 % and 1.62 %.
  European minus mean US: ConvLSTM −0.53 % [−1.28; +0.18] (SX5E) and −0.42 % [−1.29; +0.59] (DAX);
  combination −0.20 % [−0.94; +0.49] and −0.03 % [−0.94; +0.96]. All four are indeterminate against the
  ±0.3 % margin, and stay so without suspect days. The common dates are computed per method: 2,355 for
  the ConvLSTM and 2,248 for the combination (1,902 and 1,823 without suspect days).
  - *Same dates for both methods.* Requiring both methods in all five markets (2,248 dates) gives ConvLSTM
    gaps of −0.44 [−1.22; +0.31] (SX5E) and −0.28 [−1.19; +0.77] (DAX) percentage points.
  - *Caveats.* Common dates do not align closing times. Indeterminate does not mean equivalent.

**Pooled training on the three indices** (pre-registered). One network trained on the pairs of SPX,
NDX and RUT together, about 2.3 times the training pairs of the SPX alone. Each index keeps its own
scaling and early-stopping split, and nothing tells the network which index a pair comes from. Same
frozen hyperparameters and seeds as the single-index runs, test from 2013 (one walk-forward
forecasts all three indices, `configs/pooled/`). Against the single-index network on the same days
(DM, absolute loss):

| Index (days) | CNN: pooled vs single, DM p | ConvLSTM | Pooled vs persistence: CNN, ConvLSTM |
|---|---|---|---|
| SPX (3,333) | +0.08 %, 0.83 | +0.01 %, 0.94 | −1.0 %, −1.2 % (DM p ≤ 0.02) |
| NDX (3,053) | +0.17 %, 0.53 | −0.12 %, 0.34 | −1.2 %, −1.3 % (p ≤ 0.004) |
| RUT (3,458) | +0.14 %, 0.61 | −0.08 %, 0.57 | −0.8 %, −1.0 % (p ≤ 0.023) |

- No difference on any index. All six are within the seed noise: retraining the long CNN with
  seeds 5-9 moves it by 0.17 % on 2008-2026.
- The pooled networks still beat persistence about as much as the single-index ones did. The
  pooled ConvLSTM is 0.5 % better than the AR(1) on the SPX (p = 0.18).
- With 2.3 times the data and no change, sample size does not appear to limit these networks.
  Whether what is left is a limit of the information in the last five surfaces or of the
  architecture, this test cannot tell.

**Regime gate** (pre-registered). The forecast gain over persistence grows with the vol state, so
the state might change how the networks should map the surface to the forecast. The 1x1 head gets
three extra zero-initialised expert heads on the same feature map, weighted by a softmax gate.
The gate sees only the state of the surface at the close: the log 30-day ATM level, its log ratio
to the 12-month ATM, and the log mean absolute change of the 30-day ATM over 21 days. The control is
the same model with the gate fed zeros, which is the same function class as the base network.
Frozen hyperparameters, SPX 2008-2026 (4,592 days), DM on absolute loss
(`configs/gate/`):

| Comparison | CNN | ConvLSTM |
|---|---|---|
| Gated vs base network | +0.11 %, p = 0.53 | −0.05 %, p = 0.63 |
| Gated vs constant-gate control (the regime information) | +0.32 %, p = 0.09 | −0.05 %, p = 0.42 |
| Control vs base network | −0.21 %, p = 0.047 | −0.00 %, p = 0.99 |
| Gated vs persistence | −0.8 %, p = 0.07 | −1.1 %, p < 0.001 |

- The gate does not help either network. The pre-registered rule closes the line: the gated model
  had to beat its control by at least 0.3 %.
- It does not help on calm days either, where the base networks are weakest: −0.1 % and −0.0 %
  (p ≥ 0.34). The gated CNN loses 0.7 % to its control in the most volatile tercile (p = 0.05).
- The constant-gate control of the CNN, which only adds three heads, is 0.2 % better than the base
  network (p = 0.047, not adjusted), about the seed noise.
- The gate does not collapse onto one expert: its mean weights stay near one third. On 2021-2026 the
  gated CNN is 0.4 % better than the base one (p = 0.03), but so is its control (0.3 %, p = 0.06):
  the extra heads, not the regime information. The gated ConvLSTM is 0.2 % better (p = 0.23).
- The state of the surface at the close is already in the networks' level channel. Mapping it
  through a gate adds nothing.

**Mega-cap earnings** (pre-registered, phase 1). Announcements of AAPL, MSFT, NVDA, AMZN, GOOGL, META,
AVGO, TSLA, BRK/B and JPM mapped to the trading day that reacts to them: the next day after the
close, the same day before the open (`volsurf.events`, `scripts/earnings_event_study.py`). On those
days (about 30 a year) the 30-day ATM falls slightly against other days. Its standardised change
differs by −0.14 (p = 0.07, 2005-2020). The long ConvLSTM's error there differs by −0.12 vol points
(p = 0.34, 2008-2020), and its absolute error is the same as on other days. There is no
dose-response with the number of reports. The pre-registered rule (an error difference with
p < 0.05 and at least 0.05 vol points) is not met, so no earnings input is built. Practitioner
reports agree: the effect of one report lands in the weekly expiry that brackets it, and at 30 days
it is a few tenths of a vol point at most.

**Data timing** (Bloomberg Help Desk, 2026-11-30). The OVDV surface points are interpolated from
listed SPX options in an end-of-day snapshot taken about two minutes before the close. They use mid
inputs, spot moneyness (K / spot), linear interpolation in total variance across maturities and
flat extrapolation. Bloomberg's SPX surface history is said to start in 2010. The 2005-2009 rows of
`spx_v2` come from the same fields but are not covered by that statement. The year-by-year
statistics of the surface show no break in 2010, and the conclusions hold with the test starting in
2010, although training still uses 2005-2009. SPXW PX_BID and PX_ASK are the last quotes of
Bloomberg's daily window: 17:00 ET in the intraday probe. IVOL_MID is a snapshot a few minutes
before the close. OPEN_INT dated *t* includes the trading of *t* and is published on *t+1*. ES1
PX_LAST is the exchange settlement.

**Economic value** (pre-registered). Does the forecast pay for trading costs?
- *Break-even on the Bloomberg marks* (`volsurf.economics`, `scripts/break_even.py`). Holding
  `sign(forecast change)` units of vega for a day at the 30-day ATM point:
  - ConvLSTM: right 54 % of the time, 0.14 vol points a day, break-even cost 0.26 vol points per
    unit of vega traded (2008-2026);
  - CNN: break-even 0.27;
  - AR(1): break-even 0.03.

  The quoted SPXW 30-day ATM spread is about 0.19 vol points, so on paper the trade pays.
- *Real quotes* (`volsurf.straddles`, `scripts/straddle_backtest.py`). Each day of 2021-2026 the
  ConvLSTM buys or sells the ~30-day ATM straddle (sign of the forecast, one unit of vega), hedges
  delta with the forward and closes the next day. Quotes are SPXW bid and ask at 17:00 ET.
  The contract is chosen at entry from that day's quotes alone: the expiry nearest to 30 days, then
  the strike nearest to the parity forward. On 50 of the 1,446 entry days that contract has no valid
  exit quote, and those days are left out. (The first version chose among contracts quoted on both
  days, which used the exit day; correcting it changed 49 trades and no conclusion.)

| Signal (1,396 days) | Vega-only P&L on the 17:00 quote IV | Straddle, mid | Straddle, 0.5 × half-spread | Straddle, bid/ask |
|---|---|---|---|---|
| ConvLSTM | +0.11 (t = 5.4) | +0.02 (t = 0.8) | −0.11 | −0.25 (t = −7.9) |
| ConvLSTM, 10 % largest signals | +0.04 (t = 3.6) | +0.03 | +0.01 | −0.02 |
| Always short (no signal) | — | +0.05 (t = 1.7) | −0.09 | −0.23 |

  Values are vol points per day per unit of entry vega.

- The forecast does predict the next-day change of real quoted implied vols, not only of the fitted
  surface. The vega-only P&L uses the straddle's implied vol backed out of the 17:00 bid/ask mids,
  not Bloomberg's IVOL_MID, which is taken from the same pre-close snapshot as OVDV. It earns
  +0.11 vol points a day with the right sign, an annualised Sharpe of 2.2 before costs. The AR(1)
  has none of this.
- Part of it has a simpler explanation. The same vega trade earns +0.06 (t = 3.2) with the forecast
  lagged one session, and +0.05 (t = 2.8) by betting that the last change of the 30-day ATM point
  reverts. The network adds about half of its +0.11 on top of that. How much of the reversion is
  tradeable price and how much is noise shared by marks and quotes is not identified.
- A one-day straddle cannot harvest it. The delta-hedged straddle earns only +0.02 at mid
  (p = 0.40), because gamma and theta add far more noise than the vega view. Crossing the spread costs
  about 0.23 vol points a round trip, more than twice the information. Filtering on the largest
  signals brings the loss to about zero, not to a gain.
- This is the standard result of the literature (Gonçalves and Guidolin 2006; Bernales and Guidolin
  2014): daily IV-surface forecasts are statistically significant and not economically exploitable
  once a realistic bid-ask is paid on short-dated options.

**The signal as a sizer of a short-volatility book** (pre-registered; `scripts/vrp_sizing.py`).

- **Set-up:**
  - A book is short the same delta-hedged 30-day ATM straddle every day, harvesting the variance risk
    premium (VRP).
  - The constant book holds one unit of vega.
  - The sized book holds `clip(1 − z, 0, 2)` units, where `z` is the ex-ante z-score of the ConvLSTM
    forecast change (mean and standard deviation of the previous 252 forecasts): it sells less when
    the forecast says IV will rise.
- **Costs:** the half-spread on every change in size, plus a round trip of the whole position every
  21 days for rolling. The constant and sized books share the same approximation (a fresh ATM straddle
  every day).

| Book, monthly roll | Mid | Half spread | Full spread |
|---|---|---|---|
| Constant short | +0.047 (t = 1.7) | +0.041 | +0.036 |
| Sized by the ConvLSTM | +0.067 | +0.035 | +0.002 |
| Sized minus constant | +0.020 (p = 0.36) | −0.007 | −0.034 (p = 0.12) |

Values are vol points per day per unit of vega.

- **The sizer does not pay.**
  - Before costs, the timing adds about +0.02 a day (not significant).
  - The size changes by 0.44 units a day on average, and paying the half-spread on that costs about
    0.05 a day.
  - Selling less on average is not what costs: against a constant book of the same average size
    (0.80 units), the sized book still loses 0.027 a day at full spread (t = −1.1).
  - The primary test (full spread, monthly roll) fails. Halving the sensitivity (`1 − z/2`) and a
    stop-selling gate (no position when `z > 1`) do not pass either.
- **It also adds tail risk.**
  - After a volatility spike the network forecasts mean reversion, so the sized book sells twice as
    much just before the next leg of the spike, for example on 2025-04-03 and 2024-08-02.
  - Its worst day is twice that of the constant book, and the maximum drawdown is about twice as
    large.

**Monthly straddle on listed contracts** (pre-registered; `volsurf.straddle_monthly`,
`scripts/monthly_straddle.py`).

- **Set-up:** on the first session of each month, buy or sell the ATM straddle on the listed expiry
  closest to 3 months (6 months as a secondary test) according to the sign of the ConvLSTM forecast
  change at the ATM node. The expiry is the closest one among the downloaded contracts with both legs
  quoted. The position is delta-hedged daily with the put-call parity forward and closed at the next
  roll. P&L is in vol points per unit of entry vega, net of the half-spread of both legs at entry
  and exit. Confirmation window: SPX 2008-2020 (155 rolls). Inference: moving-block bootstrap (blocks
  of 3 rolls), Holm over the four confirmatory tests.

| Test (SPX, 2008-2020) | Mean per roll [95 % CI] | Verdict |
|---|---|---|
| H1 ConvLSTM net > 0 | −0.785 [−1.378, −0.151] | rejected |
| H2 ConvLSTM − short / mean reversion / reversal | −0.671 / +0.011 / −0.083 | not confirmed |
| H3 ConvLSTM 6M net > 0 (154 rolls) | −0.572 [−1.021, −0.096] | rejected |

- **The spread is the cost.** At mid the strategy makes −0.07 [−0.66, +0.60] per roll, so there is
  no evidence of a gross gain or a gross loss. Crossing the spread costs about 0.72 per roll.
- **A one-day signal does not call the one-month direction.** The sign matches the change in the
  contract's IV in 51 % of the rolls (79/155). The mean of `sign × ΔIV` is +0.31 [−0.05, +0.65]. No
  control is positive net in the SPX: systematic selling makes +0.60 at mid but −0.11 net.
- **Replications** (NDX, RUT, Euro Stoxx 50 and DAX, 2021-2026, descriptive) are negative too:
  pooled −0.54 per roll at 3 months and −0.45 at 6 months.
- **Contract IV and the constant-maturity mark diverge** in 2021-2026: the contract's IV rises while
  the 3-month ATM mark falls. A fixed strike slides along the skew as the index moves: the gap
  correlates 0.88-0.97 with the initial slope of the smile times the change in K/S in the five
  markets. This is why a signal on constant-maturity marks does not carry over to a fixed contract.
  The decomposition is a post-hoc diagnostic.
- Four rolls have no exit quote and are dropped. Picking another contract with hindsight would
  select on future availability.

**Weekly straddle on the cheapest vehicle** (pre-registered; `volsurf.straddle_weekly`,
`scripts/weekly_straddle.py`).

- **Set-up:** a cost gate run before any P&L showed that SPY options cost the least to cross
  (0.19 vol points per unit of vega per round trip, 9 % of the perfect-foresight ceiling), so SPY is
  the primary vehicle and QQQ the replica. Each week the data request fixed one pair ex ante: the
  monthly expiry closest to 30 days and the strike closest to the close. The straddle is bought or
  sold at the first close of the week according to the sign of the ConvLSTM forecast at the 30-day
  ATM node. It is delta-hedged daily and closed at the first session of the next week. A week
  without both legs quoted at the exit is dropped, never replaced. Window: 2021-2026. Inference:
  moving-block bootstrap (blocks of 4 weeks), Holm over H1 and H2.

| Test (2021-01 to 2026-09) | Weeks | Mean per week [95 % CI] | Verdict |
|---|---|---|---|
| H1 SPY ConvLSTM net > 0 | 253 | −0.406 [−0.765, −0.099] | rejected |
| H2 SPY ConvLSTM − short > 0 | 253 | −0.322 [−0.607, −0.036] | rejected |
| H3 QQQ ConvLSTM net > 0 (replica) | 229 | −0.464 [−0.902, −0.104] | rejected |

- **Cheap crossing does not rescue it.** In SPY the strategy already loses 0.22 per week at mid,
  and crossing adds 0.19. Leaving the position unhedged or adding commissions does not change the
  sign.
- **The hit rate is the base rate.** The sign matches the change in the contract's IV in 56 % of
  the SPY weeks, but the contract's IV rises in 56 % of the weeks, so always buying hits as often.
  The mean of `sign × ΔIV` is +0.12 [−0.06, +0.29].
- **No vehicle and no rule is positive net.** The ConvLSTM loses in all seven vehicles (SPY, QQQ,
  SPX, NDX, RUT, Euro Stoxx 50, DAX; descriptive), and so do selling, buying, mean reversion,
  reversal and the forecast combination. Across vehicles the net result follows the spread
  (Spearman −0.96), while capture does not grow with the spread (+0.04).
- **Consequence fixed in advance:** directional vega strategies on the one-day signal are closed.
  The signal forecasts the mark, but neither monthly nor weekly holding turns it into a net profit.

**Is the gain over persistence noise in the Bloomberg mark?** (pre-registered; `volsurf.mark_noise`,
`scripts/mark_noise.py`; a diagnostic, no P&L).

- **Question:** an OVDV mark is a fitted surface. If today's mark carries an error that disappears
  tomorrow, a model can "forecast" its reversal and beat persistence without knowing anything about
  the market. No contract trades that error.
- **Set-up:** for a listed contract (fixed expiry and strike) on consecutive sessions, compare the
  change of its quoted implied vol, `Δc`, with the change of the OVDV mark read at the contract's
  own coordinates each day (moneyness K/S and calendar days to expiry; linear in moneyness and in
  total variance, no extrapolation), `Δm*`. The forecast `f` is the predicted surface for tomorrow
  at today's coordinates minus today's mark. The estimand is
  `R = Cov(f, Δc) / Cov(f, Δm*)`: the share of the forecast's covariance with the mark that survives
  on the contract. A mark error only enters the denominator. Moving-block bootstrap, 10,000
  resamples.
- **Primary** (ConvLSTM, SPXW ~30-day ATM one-day trades, 2021-2026, 540 days): slope of `Δm*` on
  `f` 0.81 [0.40, 1.17], slope of `Δc` on `f` 0.93 [0.49, 1.34], **R = 1.15 [1.00, 1.32]**:
  the pre-registered reading is *mostly real dynamics*. The forecast covaries with the contract's
  IV at least as much as with the mark. MAE gains at the contract coordinates: +2.5 % on the mark,
  +4.4 % on the contract (both CIs include zero).
- **Control:** the AR(1), which captured nothing on quoted IVs in the straddle backtest, has a
  slope on the mark that is not distinguishable from zero, so its R is undefined, as expected.
- **Other samples** (descriptive): SPX 3-month contracts held a month (2008-2020: R 0.93
  [0.68, 1.18]; 2021-2026: 0.97 [0.86, 1.09]), 6-month (1.03 [0.90, 1.19]), ~1-month (1.13
  [0.97, 1.42]) and weekly ~30-day panels (1.23 [1.07, 1.35]). The CNN, the linear twin and the
  equal-weight combination give the same picture. The signed capture is practically the same on the
  mark and on the contract in every sample.
- **There is measurable mark noise at 1-6 months, but the model does not use it.** The mark
  reverts towards the contract: the slope of `Δm*` on today's mark-contract gap is −0.26 to −0.66,
  and the contract does not move. The forecast does not load on that gap (slope ≈ 0), and
  orthogonalising `f` to it leaves R unchanged. At 30 days it is the contract quote (17:00 mids)
  that moves towards the mark. With Bloomberg's pre-close IVOL_MID, R is 1.09 [0.99, 1.32].
- **Caveats.** The no-extrapolation rule keeps only 30-day contracts with 31-32 days to expiry:
  only Mondays and Tuesdays (540 of 1,393 days). A check outside the plan uses all days, with the
  30-day vol held flat below 30 days. It gives R = 0.77 [0.52, 0.91]: same label, but up to about a
  quarter of the 30-day signal may be mark. The test only covers the liquid ATM region (30 days to 6
  months); the 12-24 month tenors, where the AR(1) gains from noise reversion, have no contracts here.
- **Reading:** in the liquid part of the surface, the ~1 % gain over persistence is mostly
  information about the market, not cleaning of the Bloomberg mark. Trading costs are what stop it
  from being harvested.

**Monthly 95/105 strangle** (pre-registered; `volsurf.strangle`, `scripts/monthly_strangle.py`). Same
construction as the monthly straddle on 3-month SPX options, 67 rolls in 2021-2026, a window already
used for the straddle. Net P&L per roll with the ConvLSTM signal: −0.26 vol points per unit of vega
[−0.74, +0.19]; minus the straddle: −0.03 [−0.31, +0.20]. Not confirmed. The two trades are nearly the
same (correlation 0.99 at mid), so the strangle does not change the conclusion.

**Flat wings** (pre-registered; `scripts/flat_wings.py`, option `skip_flat_targets`). OVDV copies the
last quoted strike outwards when no option trades there. That touches 0.25 % of the SPX points
evaluated in 2008-2026, almost all at 30 days and 120 % moneyness, and practically none since 2021.
Retraining without those points in the loss changes the MAE on the other points by −0.19 % of
persistence [−0.39, −0.04] for the ConvLSTM and −0.28 % [−0.55, −0.07] for the CNN: indeterminate
against the ±0.3 % margin, so they stay. Most of the difference comes from 2009. The retrained
networks also recover days that were dropped for one missing point, which adds history when there is
little of it; the two effects are not separated. From 2010 the ConvLSTM is equivalent (−0.06 %).

**How large will tomorrow's move be?** (pre-registered; `volsurf.change_size`,
`scripts/change_size.py`). The models above forecast the level of the surface. Here the forecast is
the size of its change, `|IV_t - IV_{t-1}|` at each point, turned into a predictive distribution
centred on persistence with the past forecast ratios. Score: CRPS (19 quantiles), SPX, 4,339 days in
2009-2026, monthly refits. Each model adds one thing to the previous one.

| Step | Change, % of the naive CRPS [95 % CI] | Reading (±0.3 % margin, Holm) |
|---|---|---|
| EWMA of past sizes vs rolling 252-day quantiles (naive) | −3.60 [−4.95, −2.50] | better |
| Log-linear model on four EWMAs and the level vs EWMA | −1.57 [−1.96, −1.20] | better |
| + index return, range and exchange calendar | −0.08 [−0.39, +0.36] | indeterminate |
| + ConvLSTM correction | −0.24 [−0.38, −0.10] | indeterminate (below the margin) |

- **Size is far more predictable than direction.** Out-of-sample R² of the size is 0.29 for the
  log-linear model (against the 252-day mean); that of the change itself is 0.01 for the ConvLSTM
  (against persistence).
- **Most of it is persistence of the size.** The EWMA, with nothing estimated, gives about 70 % of the
  gain, and the log-linear model beats it by 1.6 %. A network is not needed.
- **Calibration:** the naive 90 % band covers 94.6 % of the changes in calm markets and 82.7 % in
  turbulent ones; the log-linear band covers 91.4 % and 90.8 % and is 9 % narrower on average.
- It holds at every tenor and in every year, and on NDX (−3.9 %) and RUT (−3.7 %).
- **A lead, tested next:** since 2019 the 30-day move on FOMC days is 33 % larger than forecast
  relative to other days, 25 % on payroll days and 11 % on CPI days (descriptive, 61 to 95 days, no
  interval).

**Do scheduled announcements help?** No (pre-registered; `scripts/announcement_days.py`). The calendar
of FOMC decisions, payrolls and CPI releases was extended back to 2005 from the Federal Reserve and the
BLS yearly schedules, checked against ALFRED, with moved dates known only from their announcement. The
log-linear model gets one coefficient per announcement and tenor, shrunk by the number of announcements
seen. The lead came from 2019-2026, so the confirmatory sample is SPX 2009-2018: 293 announcement days
out of 2,389.

| Test (SPX 2009-2018) | Estimate [95 % CI] | Reading |
|---|---|---|
| Size over forecast, announcement days vs other days | +1.0 % [−6.4, +10.1] | not shown |
| CRPS on announcement days, with vs without the calendar | +0.07 % [−0.06, +0.22] | equivalent |
| CRPS on all days | +0.01 % [0.00, +0.03] | equivalent |

- With made-up dates and an effect as large as the lead, the first test finds it 97 % of the time. The
  second is significant in 62 %, so on its own it would say less.
- The size effect appears only in the years that suggested it (2019-2026: +16 % [+1.5, +31]), and even
  there the calendar does not improve the forecast (−0.05 % [−0.18, +0.14]). Whether the effect began
  around 2019 or is chance is not identified.
- NDX and RUT agree: no gain on announcement days in any period. Modelling the day after an announcement
  does not help either (−0.13 % [−0.56, +0.25]).
- The size model stays without a calendar.

## Repository layout

```
src/volsurf/      experiment framework (see below)
configs/          one TOML file per experiment
tests/            pytest suite
notebooks/        numbered analysis notebooks (01-06 are the historical record of the first stage)
docs/             design notes and implementation plans
data/             not included (see below)
pyproject.toml    dependencies (managed with uv)
uv.lock
```

## Experiment framework

Every model runs under one walk-forward protocol, implemented once in `src/volsurf/`:

```
data.py            named surfaces (spx_v1, spx_v2, ndx_v2, rut_v2, sx5e_v2, dax_v2); hold-out read only when asked
dataset.py         build the version-2 surfaces from the raw Bloomberg files (cleaning rules)
bdh.py             reader for Bloomberg BDH workbooks saved with cached values (third download)
protocol.py        monthly refit schedule and the walk-forward runner
models/base.py     Forecaster interface: fit(history) and predict_change(history)
models/baselines.py  persistence, per-point AR(1) with Huber loss and the roll-down baselines
models/factor.py   ridge forecasts of PCA factors of the changes with HAR terms
models/torch_base.py shared network trainer (Huber loss, AdamW, early stopping, seed ensemble)
models/cnn.py      3D convolutional network over (days × tenor × moneyness)
metrics.py         MAE/RMSE by tenor and point, R² OOS, Diebold-Mariano
diagnostics.py     Clark-West, Giacomini-White, power, tables by year and by ex-ante state
combine.py         causal combination weights from each model's past out-of-sample errors
run.py, evaluate.py, diagnose.py  command-line entry points
```

**Timing convention.** The surface of day *t* is forecast with information up to the close of
*t−1*. Models predict the change over the last observed surface and the runner adds it back, so a
model that predicts zero is persistence. The runner refits each model on the first test day of every
month using only earlier dates, and asks for each day's forecast with history up to the previous
day, as a private copy of the earlier rows: a model cannot see future data even if it has a bug.
A test checks this for every model by replacing with noise all data after a date, and then all data
from that date on, and requiring identical forecasts up to that date (at a refit date and mid-month).

**Running experiments.**

```bash
uv run python -m volsurf.run configs/persistence.toml        # writes runs/persistence/
uv run python -m volsurf.run configs/cnn_conv_head.toml      # writes runs/cnn_conv_head/
uv run python -m volsurf.evaluate runs/persistence runs/cnn_conv_head
```

Each run saves its predictions (`predictions.parquet`), a copy of its config and metadata (git
commit, runtime, epochs per refit); a rerun replaces the previous run only once it is complete.
`evaluate` compares any set of runs on the days they all cover: MAE and RMSE overall, by tenor and by
grid point, R² OOS and Diebold-Mariano tests against persistence and, with `--reference NAME`,
against that run as well. A config's `surface` key picks the surface to forecast; `evaluate` and
`diagnose` take `--surface` to match it, `--start`/`--end` to evaluate a sub-period of the saved
forecasts, and `--exclude-flat` to leave out days that touch a flat-extrapolated point. A neural
config can instead give `pool`, a list of surfaces on the same calendar: one network is trained on
all of them and the run is saved once per surface, as `NAME_SURFACE`.
`gate_experts = K` adds the regime gate to a CNN (conv head) or ConvLSTM; `gate_constant = true`
feeds it zeros (the control).
Scaling statistics are fitted on the optimisation rows of each refit, not on the early-stopping
split; `scale_rows = "all"` reproduces the runs made before 2026-12-01.
Dates from 2026-10-08 onwards are a clean hold-out: both commands drop them unless `--holdout` is
passed.

**Adding a model.** A network is one `nn.Module` plus a factory like `make_cnn` and a registry entry
in `models/__init__.py`; any other model subclasses `Forecaster`. Then add a TOML config.

**Tests.** `uv run pytest` runs the suite; tests that need the (private) data are marked `slow` and
skipped when the data are missing.

## Data

The data come from a Bloomberg terminal and **are not included** in this repository for
licensing reasons, so the notebooks will not run as-is. They expect this layout:

```
data/raw/bloomberg/
├── ovdv_impvol/SPX_IMPVOL_<tenor>.csv   # tenor: 30DAY, 60DAY, 3MTH, 6MTH, 12MTH, 18MTH, 24MTH
├── spx/SPX_OHLCV.csv
├── series/series_px_last_long.csv
├── fx/fx_smile_long.csv
├── ivol_etf/ivol30d_atm_long.csv
├── macro/eco_cpi_nfp.csv
└── visita2_2026-11-28/parsed/           # second download (2005-2018 SPX, NDX, RUT, hold-out)
    ├── ovdv_2005_2018_<tenor>.csv
    ├── ovdv_holdout_<tenor>.csv
    ├── new_NDX_<tenor>.csv
    ├── new_RUT_<tenor>.csv
└── visita3_2026-12-13/                   # third download (SX5E and DAX surfaces, Excel BDH bands)
    ├── 17_SX5E_2005_2011_VAL.xlsx
    ├── D_Europa_05_06_07_15_16_VAL.xlsx
    ├── I1_DAX_R1_por_anios_VAL.xlsx
    └── extra_astra/{03_DAX_7x9,04_DAX_2021_largos_v2}_VAL.xlsx
```

`python -m volsurf.dataset` builds the version-2 surfaces (`surface_v2_{spx,ndx,rut,sx5e,dax}.pkl`, with a
`_flat.pkl` mask of flat-extrapolated points) in `data/processed/`; configs select one with
`surface = "spx_v2"` (default `spx_v1`, the 2019-2026 SPX surface). Rows from the hold-out start
(2026-10-08) are written to separate `*_holdout.pkl` files, which are opened only with `--holdout`.
NDX and RUT files carry an extra `ticker` column. The third-download workbooks hold several date
bands side by side (interval in row 1, ticker and fields in row 2, values from row 3) and keep the BDH
formulas, so `volsurf.bdh` reads the values Excel cached; overlapping bands must agree exactly.

Each `SPX_IMPVOL_<tenor>.csv` is a daily table (2019-01-02 onwards) with a `date` column and
one column per moneyness level named `<tenor>_IMPVOL_<m>%MNY_DF`, exactly as Bloomberg returns
the field (e.g. `30DAY_IMPVOL_80%MNY_DF`, `30DAY_IMPVOL_97.5%MNY_DF`), for
m ∈ {80, 90, 95, 97.5, 100, 102.5, 105, 110, 120}.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m ipykernel install --user --name vol-surfaces-tfm
uv run jupyter lab
```
