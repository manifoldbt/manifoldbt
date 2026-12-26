"""An order filled at the open is sized at the open.

`execution_price="AtOpen"` books the fill at the open of the execution bar. The
quantity has to come from that same price: when the order leaves, the close of
that bar does not exist yet. Up to 0.36.0 the engine converted a fraction of
equity to units with the execution bar's CLOSE, so the quantity depended on a
price later than the fill, and the notional at the fill could exceed the
position cap.

The bars below make the two rules impossible to confuse: the execution bar
opens at 110 and closes at 200. Half of a 100,000 account is 454.5 units at the
open and 250 at the close.

Every entry point is checked, because each one is a separate transcription of
the sizing: `run()`, the lite sweep (the fast kernel), and `run()` with a stop
loss, which sends an AtOpen fill through the general loop.
"""
import pytest

pd = pytest.importorskip("pandas")

import manifoldbt as bt  # noqa: E402
from manifoldbt.helpers import Interval, Slippage  # noqa: E402

CAPITAL = 100_000.0
DAY_NS = 86_400_000_000_000

# day:    0     1     2     3     4     5
OPEN = [100.0, 110.0, 200.0, 180.0, 150.0, 150.0]
CLOSE = [100.0, 200.0, 200.0, 150.0, 150.0, 150.0]
# Target decided on the close of each day, executed at the next open.
TARGET = [0.5, 0.5, 1.0, 1.0, 1.0, 1.0]


def _bars():
    ts = pd.date_range("2024-01-01", periods=len(OPEN), freq="D", tz="UTC")
    return pd.DataFrame({
        "timestamp": ts,
        "open": OPEN,
        "high": [max(o, c) for o, c in zip(OPEN, CLOSE)],
        "low": [min(o, c) for o, c in zip(OPEN, CLOSE)],
        "close": CLOSE,
        # The target rides in the volume column: a strategy can read it as a
        # signal without any indicator deciding where the fills land.
        "volume": TARGET,
    })


def _config(df, sizing="FractionOfEquity", max_position_pct=1.0):
    ts = pd.DatetimeIndex(df["timestamp"])
    return bt.BacktestConfig(
        universe=[1],
        time_range_start=int(ts[0].value),
        time_range_end=int(ts[-1].value) + DAY_NS,
        bar_interval=Interval.days(1),
        initial_capital=CAPITAL,
        execution=bt.ExecutionConfig(
            signal_delay=1,
            execution_price="AtOpen",
            max_position_pct=max_position_pct,
            allow_short=False,
            allow_fractional=True,
            position_sizing_mode=sizing,
        ),
        fees=bt.FeeConfig.zero(),
        slippage=Slippage.none(),
        warmup_bars=0,
    )


def _strategy():
    return bt.Strategy.create("at_open_sizing").signal("t", bt.col("volume")).size(bt.col("t"))


def _fills(result):
    t = result.trades_df()
    return list(zip(t["quantity"].tolist(), t["fill_price"].tolist()))


def test_a_fraction_is_converted_at_the_open_it_fills_at():
    df = _bars()
    result = bt.run(_strategy(), _config(df), bt.from_bars(df, "X", interval="1d"))
    fills = _fills(result)

    # Day 1: 50% of 100,000 at the open of 110, not at the close of 200.
    qty1, px1 = fills[0]
    assert px1 == pytest.approx(110.0)
    assert qty1 == pytest.approx(0.5 * CAPITAL / 110.0, rel=1e-12)

    # The target moves to 100% on day 2's close, so the order leaves at day 3's
    # open, 180. Equity is marked at that open, not at day 3's close of 150.
    cash = CAPITAL - qty1 * 110.0
    equity_at_open = cash + qty1 * 180.0
    qty2, px2 = fills[1]
    assert px2 == pytest.approx(180.0)
    assert qty1 + qty2 == pytest.approx(equity_at_open / 180.0, rel=1e-12)
    assert len(fills) == 2


def test_equity_is_marked_at_the_open_when_the_bar_moves_after_it():
    # Day 3 opens at 180 and closes at 150. A target that changes for that
    # bar is sized with an equity marked at 180.
    df = _bars()
    df["volume"] = [0.5, 0.5, 0.25, 0.25, 0.25, 0.25]
    result = bt.run(_strategy(), _config(df), bt.from_bars(df, "X", interval="1d"))
    fills = _fills(result)
    qty1 = 0.5 * CAPITAL / 110.0
    cash = CAPITAL - qty1 * 110.0
    # Decided on day 2's close (target 0.25), executed at day 3's open, 180.
    equity_at_open = cash + qty1 * 180.0
    target_units = 0.25 * equity_at_open / 180.0
    qty2, px2 = fills[1]
    assert px2 == pytest.approx(180.0)
    assert qty1 - qty2 == pytest.approx(target_units, rel=1e-12)


def test_the_position_cap_holds_at_the_fill():
    # Open 100, close 50, target 100%: sized at the close, the order bought
    # 2,000 units, 200% of the equity at the price it paid.
    df = _bars()
    df["open"] = [100.0, 100.0, 50.0, 50.0, 50.0, 50.0]
    df["close"] = [100.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    df["volume"] = [1.0] * 6
    result = bt.run(_strategy(), _config(df), bt.from_bars(df, "X", interval="1d"))
    qty, px = _fills(result)[0]
    assert px == pytest.approx(100.0)
    assert qty * px <= CAPITAL * (1 + 1e-12)
    assert qty == pytest.approx(CAPITAL / 100.0, rel=1e-12)


def test_fraction_of_initial_capital_uses_the_open_too():
    df = _bars()
    result = bt.run(
        _strategy(),
        _config(df, sizing="FractionOfInitialCapital"),
        bt.from_bars(df, "X", interval="1d"),
    )
    qty1, px1 = _fills(result)[0]
    assert px1 == pytest.approx(110.0)
    assert qty1 == pytest.approx(0.5 * CAPITAL / 110.0, rel=1e-12)


def test_the_general_loop_sizes_the_same_way():
    # A stop loss far below the market never triggers, but it takes the run off
    # the fast kernel: an AtOpen fill with exit orders goes through the general
    # loop, which has its own sizing site.
    df = _bars()
    store = bt.from_bars(df, "X", interval="1d")
    plain = bt.run(_strategy(), _config(df), store)
    # `pct` is in percent: 90 puts the stop 90% under the entry, out of reach.
    guarded = bt.run(_strategy().stop_loss(pct=90.0), _config(df), store)
    flat = lambda fills: [v for fill in fills for v in fill]  # noqa: E731
    assert len(_fills(guarded)) == len(_fills(plain)) == 2
    assert flat(_fills(guarded)) == pytest.approx(flat(_fills(plain)), rel=1e-12)
    assert float(guarded.metrics["final_equity"]) == pytest.approx(
        float(plain.metrics["final_equity"]), rel=1e-12
    )


def test_the_lite_sweep_agrees_with_run():
    df = _bars()
    store = bt.from_bars(df, "X", interval="1d")
    cfg = _config(df)
    full = bt.run(_strategy(), cfg, store)
    strategy = (
        bt.Strategy.create("at_open_sizing_sweep")
        .param("k", default=1.0)
        .signal("t", bt.col("volume") * bt.param("k"))
        .size(bt.col("t"))
    )
    lite = bt.run_sweep_lite(strategy, {"k": [1.0]}, cfg, store)[0]
    assert float(lite.final_equity) == pytest.approx(
        float(full.metrics["final_equity"]), rel=1e-12
    )


def _two_bar_frame(opens, closes, targets, lows=None):
    ts = pd.date_range("2024-01-01", periods=len(opens), freq="D", tz="UTC")
    lows = lows or [min(o, c) for o, c in zip(opens, closes)]
    return pd.DataFrame({
        "timestamp": ts,
        "open": opens,
        "high": [max(o, c) for o, c in zip(opens, closes)],
        "low": lows,
        "close": closes,
        "volume": targets,
    })


def test_a_reduction_with_an_entry_order_configured_is_sized_at_the_open():
    # An order that only reduces the position leaves at the market even when a
    # limit entry is configured, so it fills at the open. It used to be sized
    # at the close: here 366.8 units held after the reduction instead of 333.5.
    df = _two_bar_frame(
        opens=[100, 100, 100, 100, 150, 150, 150],
        closes=[100, 100, 100, 100, 120, 120, 120],
        targets=[0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4],
        # Lows under the limit, so the entry rests and then fills.
        lows=[95, 95, 95, 95, 55, 55, 55],
    )
    store = bt.from_bars(df, "X", interval="1d")
    result = bt.run(_strategy().limit_entry(offset_bps=10), _config(df), store)
    fills = _fills(result)
    assert len(fills) == 2
    (q1, p1), (q2, p2) = fills
    assert p2 == pytest.approx(150.0)
    cash = CAPITAL - q1 * p1
    expected_after = 0.4 * (cash + q1 * 150.0) / 150.0
    assert q1 - q2 == pytest.approx(expected_after, rel=1e-12)


def test_a_stop_later_in_the_bar_does_not_size_the_order_filled_at_its_open():
    # Long 50% from day 1. Day 4 opens at 100 and its low hits a stop at 95.
    # The add decided on day 3's close fills at day 4's open, before the stop,
    # and must be sized on the equity standing at that open, 100,000, not on
    # what the stop leaves later in the bar.
    opens = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    closes = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    lows = [99.0, 99.0, 99.0, 99.0, 90.0, 99.0]
    df = _two_bar_frame(opens, closes, [0.5, 0.5, 0.5, 0.8, 0.8, 0.8], lows=lows)
    store = bt.from_bars(df, "X", interval="1d")
    result = bt.run(_strategy().stop_loss(pct=5.0), _config(df), store)
    t = result.trades_df()
    entries = t[t["exit_reason"] == 0][["quantity", "fill_price"]].values.tolist()
    # From 500 to 800 units at the open of day 4.
    assert entries[0][0] == pytest.approx(0.5 * CAPITAL / 100.0, rel=1e-12)
    assert entries[1] == pytest.approx([0.3 * CAPITAL / 100.0, 100.0], rel=1e-12)
    # Then the stop, on the whole position.
    stops = t[t["exit_reason"] != 0][["quantity", "fill_price"]].values.tolist()
    assert stops[0] == pytest.approx([0.8 * CAPITAL / 100.0, 95.0], rel=1e-12)
    # The re-entry waits for the next open: 80% of what the stop left.
    assert entries[2] == pytest.approx([0.8 * (CAPITAL - 800 * 5.0) / 100.0, 100.0], rel=1e-12)
