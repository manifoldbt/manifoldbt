"""vectorbt adapter.

The timed region is what a vectorbt user writes: compute the indicators, derive
the signals, call ``Portfolio.from_signals``, read the headline metrics. The
DataFrame-to-Series conversion happens once, before timing, so neither engine
pays for data marshalling inside the measurement.

Indicator definitions are mirrored on manifoldbt's, not approximated
-------------------------------------------------------------------
* SMA: rolling mean, NaN for the first ``n-1`` bars. Identical by construction.
* EMA: ``alpha = 2/(span+1)``, seeded on the first observation, emitted from the
  first bar. That is exactly ``ewm(span=n, adjust=False)``.
* RSI: Wilder, seeded with the *simple* average of the first ``period`` deltas
  and emitted from bar ``period`` onwards. A plain ``ewm(alpha=1/period)`` over
  the whole delta series is a different indicator (it seeds on the first delta
  and emits from bar 1), which is why the seed is written explicitly here. The
  recursion itself still runs through pandas' C ``ewm``, so this is not a Python
  loop handicapping vectorbt.

Signals are fed as a *level*, not as transitions: ``entries`` is "the condition
holds", ``exits`` is "it no longer holds". With ``accumulate=False`` vectorbt
enters when flat and the level is true, which reproduces manifoldbt's
target-position semantics, including a re-entry after a bracket exit while the
condition is still true.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import vectorbt as vbt
from numba import njit

import data as data_mod
from vectorbt.portfolio.enums import StopExitPrice

from workloads import CAPITAL, FREQ, WORKLOADS

NAME = "vectorbt"


def probe() -> Dict[str, Any]:
    return {"engine": NAME, "version": vbt.__version__}


def _wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """RSI with manifoldbt's exact seeding (see module docstring)."""
    values = close.to_numpy(dtype=np.float64)
    delta = np.empty_like(values)
    delta[0] = np.nan
    delta[1:] = values[1:] - values[:-1]

    gain = np.where(delta > 0.0, delta, 0.0)
    loss = np.where(delta < 0.0, -delta, 0.0)

    # Seed at index `period` with the simple mean of the first `period` deltas,
    # then let ewm(alpha=1/period) carry Wilder's recursion from there.
    gain[:period] = np.nan
    loss[:period] = np.nan
    gain[period] = np.nanmean(np.where(delta[1 : period + 1] > 0.0, delta[1 : period + 1], 0.0))
    loss[period] = np.nanmean(np.where(delta[1 : period + 1] < 0.0, -delta[1 : period + 1], 0.0))

    alpha = 1.0 / period
    avg_gain = pd.Series(gain, index=close.index).ewm(alpha=alpha, adjust=False).mean()
    avg_loss = pd.Series(loss, index=close.index).ewm(alpha=alpha, adjust=False).mean()

    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 -> RSI is 100 by definition (matches the engine).
    return out.where(avg_loss != 0.0, 100.0)


def indicators(key: str, close: pd.Series) -> Dict[str, pd.Series]:
    """Indicator series for a workload. Used by the timed path and by the
    definition check, so the two can never drift apart."""
    p = WORKLOADS[key].params
    if key in ("sma_cross", "sma_cross_metrics", "bracket_sl_tp",
               "sma_cross_costs", "multi_asset"):
        return {
            "fast": close.rolling(p["fast"]).mean(),
            "slow": close.rolling(p["slow"]).mean(),
        }
    if key == "ema_rsi_fees":
        return {
            "fast": close.ewm(span=p["fast"], adjust=False).mean(),
            "slow": close.ewm(span=p["slow"], adjust=False).mean(),
            "rsi": _wilder_rsi(close, p["rsi_period"]),
        }
    raise KeyError(f"unknown workload {key!r}")


def _level(key: str, ind: Dict[str, pd.Series]) -> pd.Series:
    p = WORKLOADS[key].params
    if key in ("sma_cross", "sma_cross_metrics", "bracket_sl_tp",
               "sma_cross_costs", "multi_asset"):
        return (ind["fast"] > ind["slow"]).fillna(False)
    if key == "ema_rsi_fees":
        return (
            (ind["fast"] > ind["slow"])
            & (ind["rsi"] > p["rsi_lo"])
            & (ind["rsi"] < p["rsi_hi"])
        ).fillna(False)
    raise KeyError(f"unknown workload {key!r}")


def prepare(key: str, df, workdir: str | None = None) -> Callable[[], Dict[str, Any]]:
    """Untimed setup; returns the closure the harness times."""
    p = WORKLOADS[key].params
    index = pd.DatetimeIndex(df["timestamp"])
    close = pd.Series(df["close"].to_numpy(dtype=np.float64), index=index)
    open_ = pd.Series(df["open"].to_numpy(dtype=np.float64), index=index)
    high = pd.Series(df["high"].to_numpy(dtype=np.float64), index=index)
    low = pd.Series(df["low"].to_numpy(dtype=np.float64), index=index)
    fees = float(p.get("fee_bps", 0.0)) / 10_000.0

    if key == "kalman_trend":
        return _prepare_kalman(p, close, fees)
    if key == "pairs_zscore":
        return _prepare_pairs(p, df, index, fees)
    if key == "xs_reversal":
        return _prepare_xs(p, df, index, fees)

    if "units" in p:
        size, size_type = p["units"], "amount"
    else:
        size, size_type = p["alloc"], "percent"
    slippage = float(p.get("slippage_bps", 0.0)) / 10_000.0
    wants_metrics = bool(p.get("metrics"))
    assets = int(p.get("assets", 1))
    sl = p["sl_pct"] / 100.0 if "sl_pct" in p else None
    tp = p["tp_pct"] / 100.0 if "tp_pct" in p else None

    if assets > 1:
        # One book, not five. `from_signals` on a frame of columns builds five
        # independent portfolios unless it is told otherwise, and five separate
        # books is a different question from the one manifoldbt answers when it
        # walks a universe. `group_by` with `cash_sharing` is the spelling that
        # asks the same thing. With fixed-unit sizing the cash constraint never
        # binds, which is what lets the two agree at all: on a fraction of
        # equity they would also have to agree on which asset gets the cash
        # first, and that is policy rather than arithmetic.
        frames = data_mod.make_universe(len(df), assets)
        closes = pd.DataFrame(
            {"A%d" % sid: f["close"].to_numpy(dtype=np.float64)
             for sid, f in frames.items()},
            index=index,
        )

        def run_multi() -> Dict[str, Any]:
            fast = closes.rolling(p["fast"]).mean()
            slow = closes.rolling(p["slow"]).mean()
            level = (fast > slow).fillna(False)
            portfolio = vbt.Portfolio.from_signals(
                closes, entries=level, exits=~level,
                init_cash=CAPITAL, size=size, size_type=size_type,
                fees=fees, slippage=slippage, direction="longonly",
                accumulate=False, freq=FREQ,
                group_by=True, cash_sharing=True,
            )
            total_return = float(portfolio.total_return())
            trades = portfolio.trades
            return {
                "total_return": total_return,
                "final_equity": CAPITAL * (1.0 + total_return),
                "round_trips": int(trades.closed.count()),
                "fills": None,
                "total_fees": float(trades.records["entry_fees"].sum()
                                    + trades.records["exit_fees"].sum()),
            }

        return run_multi

    def run() -> Dict[str, Any]:
        level = _level(key, indicators(key, close))
        portfolio = vbt.Portfolio.from_signals(
            close,
            entries=level,
            exits=~level,
            open=open_,
            high=high,
            low=low,
            init_cash=CAPITAL,
            size=size,
            size_type=size_type,
            fees=fees,
            slippage=slippage,
            sl_stop=sl,
            tp_stop=tp,
            stop_exit_price=StopExitPrice.StopMarket,
            direction="longonly",
            accumulate=False,
            freq=FREQ,
        )
        total_return = float(portfolio.total_return())
        trades = portfolio.trades
        out = {
            "total_return": total_return,
            "final_equity": CAPITAL * (1.0 + total_return),
            "round_trips": int(trades.closed.count()),
            "fills": None,  # vectorbt books round-trips, not individual fills
            "total_fees": float(trades.records["entry_fees"].sum()
                                + trades.records["exit_fees"].sum()),
        }
        if wants_metrics:
            out.update(_summary(portfolio))
        return out

    return run


def _headline(portfolio) -> Dict[str, Any]:
    """What the gate reads, off a portfolio that is one book."""
    total_return = float(portfolio.total_return())
    trades = portfolio.trades
    return {
        "total_return": total_return,
        "final_equity": CAPITAL * (1.0 + total_return),
        "round_trips": int(trades.closed.count()),
        "fills": None,  # vectorbt books round-trips, not individual fills
        "total_fees": float(trades.records["entry_fees"].sum()
                            + trades.records["exit_fees"].sum()),
    }


@njit
def _kalman_level_nb(close: np.ndarray, q: float, r: float) -> np.ndarray:
    """A scalar Kalman filter of the close, on the reference's exact recursion.

    Local level, fixed process noise ``q`` and measurement noise ``r``. The
    state starts on the first close with a variance of 1, and the update runs
    on the first bar as on every other (it leaves the level on the first close
    and shrinks the variance), which is what ``manifoldbt.indicators.kalman``
    does: checked bar by bar, the two series are bit-identical.

    A recursion has no vectorised spelling, so this is the loop a vectorbt user
    writes, compiled with numba like vectorbt's own kernels. Its compilation
    lands in the warmup call, with theirs.
    """
    out = np.empty_like(close)
    level = close[0]
    variance = 1.0
    for i in range(close.shape[0]):
        predicted = variance + q
        gain = predicted / (predicted + r)
        level = level + gain * (close[i] - level)
        variance = (1.0 - gain) * predicted
        out[i] = level
    return out


def _prepare_kalman(p, close: pd.Series, fees: float) -> Callable[[], Dict[str, Any]]:
    values = close.to_numpy()
    upper = 1.0 + p["margin_bps"] / 10_000.0
    lower = 1.0 - p["margin_bps"] / 10_000.0

    def run() -> Dict[str, Any]:
        level = _kalman_level_nb(values, p["q"], p["r"])
        long = values > level * upper
        short = values < level * lower
        # Levels again: long while the close is above the band, short while it
        # is below, flat in between. A bar that goes from one side of the band
        # to the other is one order that reverses the position, on both sides.
        portfolio = vbt.Portfolio.from_signals(
            close, entries=long, exits=~long, short_entries=short, short_exits=~short,
            init_cash=CAPITAL, size=p["units"], size_type="amount", fees=fees,
            accumulate=False, freq=FREQ,
        )
        return _headline(portfolio)

    return run


def _prepare_pairs(p, df, index, fees: float) -> Callable[[], Dict[str, Any]]:
    frames = data_mod.workload_frames(p, df)
    closes = pd.DataFrame(
        {symbol: frame["close"].to_numpy(dtype=np.float64) for symbol, frame in frames.items()},
        index=index,
    )
    window, z_window = p["beta_window"], p["z_window"]
    entry, exit_ = p["entry"], p["exit"]
    # One row, one size per column: PAIRX then PAIRY.
    size = np.array([[p["units_x"], p["units_y"]]])

    def run() -> Dict[str, Any]:
        # Log prices relative to the first bar, not raw log prices. A
        # regression with an intercept does not see a constant shift, so the
        # beta, the spread and the z-score are the same quantities; what
        # changes is how many digits pandas keeps. Its rolling covariance is a
        # mean of products minus a product of means, and on raw log prices
        # (around 4.6, moving by 1e-3 inside a window) that subtraction costs
        # it seven digits: measured against a per-window recomputation at
        # 20,000 bars, the z-score is off by up to 4.0e-9 on raw log prices
        # and 2.6e-12 on shifted ones, where the reference is at 1.2e-11. Left
        # as it was, a z-score landing that close to a band would have put the
        # two engines one bar apart for a reason that is neither's strategy.
        x = np.log(closes["PAIRX"] / closes["PAIRX"].iloc[0])
        y = np.log(closes["PAIRY"] / closes["PAIRY"].iloc[0])
        # The reference's definitions, spelled in pandas: the beta is
        # cov(y, x) / var(x) over the window (the ddof cancels), the spread is
        # the residual of that regression on the current bar, and the z-score
        # divides by the population standard deviation. All of them are NaN
        # until their window is full, as on the other side.
        rolling_x, rolling_y = x.rolling(window), y.rolling(window)
        beta = rolling_y.cov(x) / rolling_x.var()
        spread = (y - rolling_y.mean()) - beta * (x - rolling_x.mean())
        rolling_spread = spread.rolling(z_window)
        z = ((spread - rolling_spread.mean()) / rolling_spread.std(ddof=0)).to_numpy()
        # Hysteresis without a loop: write the state where the z-score decides
        # one (beyond the entry band, or inside the exit band), leave NaN in
        # between, and carry the last decision forward.
        decided = np.where(z >= entry, -1.0,
                           np.where(z <= -entry, 1.0,
                                    np.where(np.abs(z) <= exit_, 0.0, np.nan)))
        state = pd.Series(decided, index=index).ffill().to_numpy()
        long_spread = state == 1.0
        short_spread = state == -1.0
        # Long the spread is long PAIRY and short PAIRX.
        long = np.column_stack([short_spread, long_spread])
        short = np.column_stack([long_spread, short_spread])
        portfolio = vbt.Portfolio.from_signals(
            closes, entries=long, exits=~long, short_entries=short, short_exits=~short,
            init_cash=CAPITAL, size=size, size_type="amount", fees=fees,
            accumulate=False, freq=FREQ,
            group_by=True, cash_sharing=True,
        )
        return _headline(portfolio)

    return run


def _prepare_xs(p, df, index, fees: float) -> Callable[[], Dict[str, Any]]:
    frames = data_mod.workload_frames(p, df)
    closes = pd.DataFrame(
        {symbol: frame["close"].to_numpy(dtype=np.float64) for symbol, frame in frames.items()},
        index=index,
    )
    count, legs, lookback = p["assets"], p["legs"], p["lookback"]
    rebalance = index.minute == p["rebalance_minute"]

    def run() -> Dict[str, Any]:
        trailing = closes / closes.shift(lookback) - 1.0
        # Ranked on the rebalance bars only. The book does not move on the
        # others, so a vectorbt user has no reason to rank them, and the
        # reference, which ranks every bar, gets no such shortcut. Ordinal
        # ranks, 1 for the weakest: the reference's percent rank cut at the
        # same place. A row that is still NaN ranks nothing and trades nothing.
        rank = trailing[rebalance].rank(axis=1)
        weakest = rank <= legs
        strongest = rank > count - legs

        def on_every_bar(book: pd.DataFrame) -> pd.DataFrame:
            return book.reindex(index, fill_value=False)

        portfolio = vbt.Portfolio.from_signals(
            closes,
            entries=on_every_bar(weakest), exits=on_every_bar(~weakest),
            short_entries=on_every_bar(strongest), short_exits=on_every_bar(~strongest),
            init_cash=CAPITAL, size=p["units"], size_type="amount", fees=fees,
            accumulate=False, freq=FREQ,
            group_by=True, cash_sharing=True,
        )
        return _headline(portfolio)

    return run


def _summary(portfolio) -> Dict[str, Any]:
    """The same performance summary manifoldbt returns from every run.

    Written out by hand rather than through ``pf.sharpe_ratio()`` and friends for
    two reasons. First, basis: manifoldbt computes its ratios on *daily* returns
    annualised by sqrt(365) and its drawdown at full bar resolution, while
    vectorbt's accessors annualise at the data's own frequency, so the native
    calls would return different numbers and the comparison would be timing two
    different computations. Second, speed: this version is measurably faster than
    a single native accessor on the same data, so vectorbt is credited with the
    quicker of the two paths available to it.

    The cost that dominates either way is materialising the equity curve, which
    ``from_signals`` defers until a risk metric asks for it.
    """
    equity = portfolio.value()
    drawdown = float((equity / equity.cummax() - 1.0).min())

    daily = equity.resample("1D").last().dropna()
    returns = daily.pct_change().dropna()
    annualiser = np.sqrt(365.0)
    deviation = returns.std(ddof=1)
    downside = returns[returns < 0].std(ddof=1)
    mean = returns.mean()
    return {
        "max_drawdown": drawdown,
        "sharpe": float(mean / deviation * annualiser),
        "sortino": float(mean / downside * annualiser),
        "volatility": float(deviation * annualiser),
    }
