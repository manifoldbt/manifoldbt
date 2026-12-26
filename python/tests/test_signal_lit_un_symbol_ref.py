"""A signal built on another symbol is a signal like any other.

The guide has always said that signals read each other by name. One that
contained a ``symbol_ref()`` could only be read by the sizing rule: another
signal reading it stopped the run on ``unknown input column``. Each strategy
here is written as a chain of named signals and as one folded expression, and
the two must give the same run, whichever entry point plays it.
"""
import numpy as np
import pytest

import manifoldbt as bt
from manifoldbt.expr import col, lit, param, symbol_ref, when
from manifoldbt.helpers import Interval

pd = pytest.importorskip("pandas")

N = 400
UNIVERSE = ["AAA", "BBB", "CCC"]


def _frame(seed):
    close = 100.0 + np.cumsum(np.random.default_rng(seed).normal(0.0, 0.5, N))
    return pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=N, freq="1h", tz="UTC"),
        "open": close, "high": close + 0.5, "low": close - 0.5,
        "close": close, "volume": [10.0] * N,
    })


@pytest.fixture(scope="module")
def frames():
    return {name: _frame(seed) for seed, name in enumerate(UNIVERSE, start=1)}


@pytest.fixture(scope="module")
def store(frames):
    return bt.from_bars(frames)


def _cfg(**kw):
    start, end = bt.time_range("2022-01-01", "2022-02-01")
    base = dict(
        universe=UNIVERSE,
        time_range_start=start,
        time_range_end=end,
        bar_interval=Interval.hours(1),
        initial_capital=10_000.0,
        execution=bt.ExecutionConfig(signal_delay=1, allow_short=True, max_position_pct=1.0),
        fees=bt.FeeConfig.zero(),
        slippage=bt.Slippage.none(),
    )
    base.update(kw)
    return bt.BacktestConfig(**base)


def _side(x):
    return when(x > lit(0.0), lit(0.3), lit(-0.3))


def _ratio():
    return col("close") / symbol_ref("BBB", "close")


def _chained(window=20):
    return (bt.Strategy.create("chained")
            .signal("ratio", _ratio())
            .signal("z", col("ratio").zscore(window))
            .signal("pos", _side(col("z")))
            .size(col("pos")))


def _folded(window=20):
    pos = _side(_ratio().zscore(window))
    return bt.Strategy.create("folded").signal("pos", pos).size(pos)


def _curve(result):
    return result.equity_df()["equity"].to_numpy()


def test_a_chain_of_signals_runs_as_the_folded_expression(store):
    chained = bt.run(_chained(), _cfg(), store)
    folded = bt.run(_folded(), _cfg(), store)
    assert len(chained.trades_df()) > 20
    assert np.array_equal(_curve(chained), _curve(folded))


def test_the_names_do_not_decide_the_order(store):
    # Alphabetically, the reader comes first here.
    strategy = (bt.Strategy.create("reversed")
                .signal("zz", _ratio())
                .signal("mm", col("zz").zscore(20))
                .signal("aa", _side(col("mm")))
                .size(col("aa")))
    assert np.array_equal(
        _curve(bt.run(strategy, _cfg(), store)), _curve(bt.run(_folded(), _cfg(), store))
    )


def test_the_target_is_the_one_a_dataframe_gives(store, frames):
    ratio = frames["AAA"]["close"] / frames["BBB"]["close"]
    above = ratio > ratio.shift(1)
    strategy = (bt.Strategy.create("vs-pandas")
                .signal("ratio", _ratio())
                .signal("up", when(col("ratio") > col("ratio").lag(1), lit(1.0), lit(0.0)))
                .size(when(col("symbol_id") == lit(1), col("up"), lit(0.0))))
    cfg = _cfg(execution=bt.ExecutionConfig(
        signal_delay=1, position_sizing_mode="Units", max_position_pct=1.0))
    curve = bt.run(strategy, cfg, store).equity_df()
    held = above.astype(float).shift(1).fillna(0.0)          # filled one bar later
    pnl = (held.shift(1).fillna(0.0) * frames["AAA"]["close"].diff().fillna(0.0)).cumsum()
    expected = pd.Series(10_000.0 + pnl.to_numpy(), index=frames["AAA"]["timestamp"])
    # On the rows the run gives back: every bar, or the last one of each day.
    rows = pd.to_datetime(curve["timestamp"], utc=True)
    assert len(rows) >= 17
    assert np.allclose(curve["equity"], expected.loc[rows], atol=1e-6)


def test_a_reference_can_name_a_signal_built_on_a_reference(store):
    chained = (bt.Strategy.create("ref-of-ref")
               .signal("spread", col("close") - symbol_ref("CCC", "close"))
               .signal("theirs", symbol_ref("BBB", "spread"))
               .signal("pos", _side(col("theirs")))
               .size(col("pos")))
    pos = _side(symbol_ref("BBB", "close") - symbol_ref("CCC", "close"))
    folded = bt.Strategy.create("flat").signal("pos", pos).size(pos)
    assert np.array_equal(
        _curve(bt.run(chained, _cfg(), store)), _curve(bt.run(folded, _cfg(), store))
    )


def test_an_entry_level_can_read_the_chain(store):
    def with_level(strategy):
        return strategy.limit_entry(signal="level")

    chained = with_level(
        bt.Strategy.create("level-chained")
        .signal("ratio", _ratio())
        .signal("level", col("close") * (lit(1.0) - abs(col("ratio") - lit(1.0)) * lit(0.01)))
        .size(lit(0.3)))
    folded = with_level(
        bt.Strategy.create("level-folded")
        .signal("level", col("close") * (lit(1.0) - abs(_ratio() - lit(1.0)) * lit(0.01)))
        .size(lit(0.3)))
    a, b = (bt.run(s, _cfg(), store) for s in (chained, folded))
    assert len(a.trades_df()) > 0
    assert np.array_equal(_curve(a), _curve(b))


def test_a_cross_sectional_signal_feeds_another_one(store):
    # The guide's own recipe, against the threshold written in the sizing rule.
    def ranked(name):
        return (bt.Strategy.create(name)
                .signal("mom", col("close").pct_change(20))
                .signal("rank", col("mom").cs_rank()))

    chained = (ranked("in-a-signal")
               .signal("pos", when(col("rank") > 0.8, 0.1, 0.0))
               .size(col("pos")))
    in_sizing = ranked("in-the-sizing").size(when(col("rank") > 0.8, 0.1, 0.0))
    a, b = (bt.run(s, _cfg(), store) for s in (chained, in_sizing))
    assert len(a.trades_df()) > 5
    assert np.array_equal(_curve(a), _curve(b))


def test_a_nested_cross_sectional_op_is_refused(store):
    # Accepted before, and wrong: the scaling was dropped, the quantile traded.
    picked = when(col("close") >= col("close").cs_quantile(0.5), 1.0, 0.0)
    strategy = (bt.Strategy.create("nested")
                .signal("w", picked.cs_scale())
                .size(col("w")))
    with pytest.raises(Exception, match="separate signal"):
        bt.run(strategy, _cfg(), store)


@pytest.mark.parametrize("sweep", ["run_sweep", "run_sweep_lite"])
def test_sweeps_read_the_chain_too(store, sweep):
    windows = [10, 20, 40]
    results = getattr(bt, sweep)(
        _chained(param("window", default=20)), {"window": windows}, _cfg(), store)
    swept = [r.metrics["total_return"] for r in results]
    alone = [bt.run(_folded(w), _cfg(), store).metrics["total_return"] for w in windows]
    assert swept == alone
    assert len(set(swept)) == 3
