"""Deterministic synthetic OHLCV bars, identical for every engine.

One generator, one seed, one fingerprint. Both engines receive the *same*
DataFrame object; nothing about the data can differ between them.

Two properties are deliberate, not incidental:

* ``open == previous close`` (no overnight gap). A bar that gaps through a stop
  is the one place where two engines can legitimately disagree on the fill price
  while both being correct. Removing gaps removes that whole class of false
  parity failures, so a real semantic drift is the only thing left that can trip
  the gate.
* the intrabar range is wide enough that percentage stops and targets actually
  trigger, otherwise the bracket workload would measure an empty branch.

The bars are also the same on every machine, which is what lets two runs on two
machines be joined on the digest. The walk is built from additions and
multiplications only, each rounded exactly by IEEE 754 whatever the CPU. It
used to be ``exp(cumsum(log returns))``, and numpy's ``exp`` is not that: its
AVX-512 kernel, glibc's and the Windows runtime's each round some values
differently, so the same seed gave three datasets (and two GitHub runners of
different generations, two digests).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

DEFAULT_SEED = 20260816


def make_ohlcv(
    rows: int,
    *,
    seed: int = DEFAULT_SEED,
    freq: str = "1min",
    start: str = "2020-01-01",
    vol: float = 3e-4,
    drift: float = 2e-7,
) -> pd.DataFrame:
    """A gap-free random walk of ``rows`` bars, reproducible from ``seed``."""
    rng = np.random.default_rng(seed)

    ret = rng.normal(drift, vol, size=rows)
    # A sequential product: no transcendental function, no reassociation.
    close = 100.0 * np.cumprod(1.0 + ret)

    open_ = np.empty(rows, dtype=np.float64)
    open_[0] = 100.0
    open_[1:] = close[:-1]

    # Intrabar excursion beyond the open/close body, as a fraction of price.
    wick = rng.uniform(0.2, 1.8, size=rows) * vol * close
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    high = body_hi + wick
    low = np.maximum(body_lo - wick, 1e-8)

    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=rows, freq=freq, tz="UTC"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100.0, 10_000.0, size=rows),
        }
    )


def make_universe(rows: int, count: int, *, seed: int = DEFAULT_SEED) -> dict:
    """`count` independent series, keyed by the symbol id each engine will use.

    Independent, not correlated: a portfolio of copies of one asset would let a
    position-sizing bug cancel itself out across the book, which is exactly the
    class of mistake a multi-asset workload exists to catch. The seeds are
    spaced far apart and derived from the same base, so the whole universe is
    reproducible from `seed` alone and the first symbol is bit-identical to the
    single-asset series of the same length.
    """
    return {i + 1: make_ohlcv(rows, seed=seed + 1000 * i) for i in range(count)}


def _bars_from_close(close: np.ndarray, first_open: float, rng, vol: float,
                     freq: str, start: str) -> pd.DataFrame:
    """Gap-free OHLCV around a close series, by the rules ``make_ohlcv`` uses."""
    rows = len(close)
    open_ = np.empty(rows, dtype=np.float64)
    open_[0] = first_open
    open_[1:] = close[:-1]
    wick = rng.uniform(0.2, 1.8, size=rows) * vol * close
    high = np.maximum(open_, close) + wick
    low = np.maximum(np.minimum(open_, close) - wick, 1e-8)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=rows, freq=freq, tz="UTC"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100.0, 10_000.0, size=rows),
        }
    )


def _mean_reverting(shocks: np.ndarray, reversion: float) -> np.ndarray:
    """An Ornstein-Uhlenbeck level: ``s[t] = (1 - reversion) * s[t-1] + shock[t]``.

    A plain Python loop on purpose. Each step is one multiplication and one
    addition on doubles, rounded the same way on every CPU; a vectorised filter
    would be free to reassociate them.
    """
    keep = 1.0 - reversion
    level = 0.0
    out = np.empty(len(shocks), dtype=np.float64)
    for i, shock in enumerate(shocks.tolist()):
        level = keep * level + shock
        out[i] = level
    return out


# Seed offsets of the derived datasets, far from the ones `make_universe` uses
# (multiples of 1000 from the base), so no two series ever share a stream.
_PAIR_OFFSET = 500_000
_FACTOR_OFFSET = 700_000


def make_pair(
    rows: int,
    *,
    seed: int = DEFAULT_SEED,
    freq: str = "1min",
    start: str = "2020-01-01",
    vol: float = 3e-4,
    drift: float = 2e-7,
    loading: float = 0.8,
    reversion: float = 0.02,
    spread_vol: float = 8e-4,
    first_price: float = 50.0,
) -> dict:
    """Two cointegrated series, ``{"PAIRX": frame, "PAIRY": frame}``.

    ``PAIRX`` is ``make_ohlcv(rows)`` bit for bit. ``PAIRY`` moves with it
    through a fixed loading and carries a mean-reverting spread on top:

        ret_y[t] = loading * ret_x[t] + (s[t] - s[t-1])
        s[t]     = (1 - reversion) * s[t-1] + shock[t]

    so the log of ``PAIRY`` stays within ``s`` of ``loading`` times the log of
    ``PAIRX`` (up to second-order terms that drift slowly, which is what a
    rolling hedge ratio is for). ``s`` has a half-life of ``ln 2 / reversion``
    bars, 35 at the default, and a stationary standard deviation of
    ``spread_vol / sqrt(2 * reversion)``, 0.4% at the default.

    Additions and multiplications only, like the walk itself: the returns of
    ``PAIRX`` are its own draws again, not a ratio of its closes, and the close
    is a sequential product.
    """
    base = make_ohlcv(rows, seed=seed, freq=freq, start=start, vol=vol, drift=drift)
    ret_x = np.random.default_rng(seed).normal(drift, vol, size=rows)

    rng = np.random.default_rng(seed + _PAIR_OFFSET)
    spread = _mean_reverting(rng.normal(0.0, spread_vol, size=rows), reversion)
    step = np.empty(rows, dtype=np.float64)
    step[0] = spread[0]
    step[1:] = spread[1:] - spread[:-1]
    close = first_price * np.cumprod(1.0 + (loading * ret_x + step))
    other = _bars_from_close(close, first_price, rng, vol, freq, start)
    return {"PAIRX": base, "PAIRY": other}


def make_factor_universe(
    rows: int,
    count: int,
    *,
    seed: int = DEFAULT_SEED,
    freq: str = "1min",
    start: str = "2020-01-01",
    factor_vol: float = 2e-4,
    idio_vol: float = 2e-4,
    reversion: float = 0.01,
    dislocation_vol: float = 5e-4,
    drift: float = 2e-7,
) -> dict:
    """``count`` series that share one factor, ``{"X01": frame, ...}``.

    Each return is a loading on a common factor, an idiosyncratic shock, and
    the step of a mean-reverting dislocation of the asset's own:

        ret_i[t] = loading_i * f[t] + e_i[t] + (s_i[t] - s_i[t-1])

    The loadings are spread evenly from 0.5 to 1.5. The dislocation is what a
    cross-sectional reversal strategy trades: an asset that ran ahead of the
    others over the last hour tends to give some of it back. Without it the
    workload would be a fee-paying random book, which no one runs.

    The idiosyncratic shocks are continuous and independent, so two assets
    never share a trailing return: the ranks are free of ties, which
    ``test_data.py`` checks rather than assumes.
    """
    factor = np.random.default_rng(seed + _FACTOR_OFFSET).normal(0.0, factor_vol, size=rows)
    frames = {}
    for i in range(count):
        rng = np.random.default_rng(seed + _FACTOR_OFFSET + 1000 * (i + 1))
        loading = 0.5 + i / (count - 1) if count > 1 else 1.0
        own = rng.normal(drift, idio_vol, size=rows)
        dislocation = _mean_reverting(rng.normal(0.0, dislocation_vol, size=rows), reversion)
        step = np.empty(rows, dtype=np.float64)
        step[0] = dislocation[0]
        step[1:] = dislocation[1:] - dislocation[:-1]
        close = 100.0 * np.cumprod(1.0 + (loading * factor + own + step))
        frames["X%02d" % (i + 1)] = _bars_from_close(
            close, 100.0, rng, factor_vol + idio_vol, freq, start)
    return frames


def workload_frames(params: dict, base: pd.DataFrame) -> dict:
    """Symbol -> frame for a workload that trades a derived dataset.

    Every adapter calls this with the workload's parameters and the frame the
    runner generated, so the three engines cannot be handed different series.
    The dict order is the symbol order: the first symbol gets id 1.
    """
    kind = params.get("data")
    if kind == "pair":
        return make_pair(len(base))
    if kind == "factor_universe":
        return make_factor_universe(len(base), int(params["assets"]))
    raise KeyError("no derived dataset named {!r}".format(kind))


def digest_frames(frames: dict) -> str:
    """One fingerprint for a set of series, symbol names included."""
    h = hashlib.sha256()
    for symbol, frame in frames.items():
        h.update(symbol.encode("ascii"))
        h.update(digest(frame).encode("ascii"))
    return h.hexdigest()[:16]


def digest(df: pd.DataFrame) -> str:
    """Short content fingerprint of the bars, recorded in the result envelope.

    Anyone re-running the harness can compare this before comparing timings: a
    different digest means a different dataset, which makes the numbers
    incomparable no matter how clean the machine was.
    """
    h = hashlib.sha256()
    for column in ("open", "high", "low", "close", "volume"):
        h.update(np.ascontiguousarray(df[column].to_numpy(dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]
