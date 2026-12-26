"""run_portfolio refuses what it does not apply, and details each strategy.

Rebalancing, exposure caps and loss limits act on strategies that are still
running. A portfolio run takes each strategy alone to its end and adds the
curves up, so these settings changed nothing: the curve was the same to the
bit with and without them, and nothing said so. They are refused by name,
before anything is read.

``result.per_strategy`` was documented and raised ``AttributeError``.
"""
import numpy as np
import pandas as pd
import pytest

import manifoldbt as bt
from manifoldbt.expr import col, when
from manifoldbt.helpers import Interval
from manifoldbt.indicators import sma

N_BARS = 600
CAPITAL = 10_000.0

SETTINGS = {
    "max_drawdown": lambda p: p.max_drawdown(pct=20.0),
    "strategy_kill_switch": lambda p: p.strategy_kill_switch("trend", max_loss_pct=10.0),
    "max_gross_exposure": lambda p: p.max_gross_exposure(pct=150.0),
    "max_net_exposure": lambda p: p.max_net_exposure(pct=50.0),
    "rebalance_periodic": lambda p: p.rebalance_periodic(every_n_bars=30),
    "rebalance_threshold": lambda p: p.rebalance_threshold(drift_pct=5.0),
}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, N_BARS)))
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=N_BARS, freq="1h", tz="UTC"),
        "open": close, "high": close * 1.004, "low": close * 0.996,
        "close": close, "volume": 1000.0,
    })
    root = tmp_path_factory.mktemp("portfolio_settings")
    return bt.import_dataframe(
        bars, symbol="TEST", symbol_id=1, interval="1h",
        data_root=str(root / "data"), metadata_db=str(root / "meta.sqlite"),
    )


@pytest.fixture(params=[None, Interval.days(1)], ids=["each-bar", "each-day"])
def output(request):
    """How often a run writes its curve down."""
    return request.param


def _config(capital: float = CAPITAL, output=None) -> bt.BacktestConfig:
    start, end = bt.time_range("2023-01-01", "2023-02-01")
    return bt.BacktestConfig(
        universe=[1], time_range_start=start, time_range_end=end,
        bar_interval=Interval.hours(1), initial_capital=capital, warmup_bars=30,
        execution=bt.ExecutionConfig(signal_delay=1, allow_short=True),
        output_resolution=output,
    )


_UP = sma(col("close"), 5) > sma(col("close"), 25)


def _trend(name: str = "trend") -> bt.Strategy:
    return bt.Strategy.create(name).signal("up", _UP).size(when(_UP, 1.0, 0.0))


def _fade(name: str = "fade") -> bt.Strategy:
    return bt.Strategy.create(name).signal("up", _UP).size(when(_UP, -0.5, 0.5))


def _portfolio() -> bt.Portfolio:
    # Not in alphabetical order: the breakdown must keep the portfolio's.
    return bt.Portfolio().strategy(_trend(), weight=0.6).strategy(_fade(), weight=0.3)


def _curve(result) -> np.ndarray:
    return np.asarray(result.equity_curve, dtype=np.float64)


# ---------------------------------------------------------------------------
# What a run does not apply
# ---------------------------------------------------------------------------


def test_every_call_of_the_builder_is_either_applied_or_refused():
    """A setting added to the builder has to be put on one side or the other."""
    calls = {n for n in vars(bt.Portfolio) if not n.startswith("_")}
    assert calls - set(SETTINGS) == {"strategy", "no_rebalance", "to_json"}


@pytest.mark.parametrize("name", SETTINGS)
def test_a_setting_that_is_not_applied_is_refused_by_name(name):
    portfolio = SETTINGS[name](_portfolio())
    # Neither a config nor a store: the refusal comes before they are read.
    with pytest.raises(bt.ConfigError) as err:
        bt.run_portfolio(portfolio, None, None)
    msg = str(err.value)
    assert f"does not apply {name}():" in msg
    assert "Remove this call from the Portfolio: the result is the same without it." in msg


def test_several_settings_are_named_at_once():
    portfolio = (
        _portfolio()
        .strategy_kill_switch("trend", 10.0)
        .strategy_kill_switch("fade", 10.0)
        .rebalance_periodic(30)
        .max_drawdown(20.0)
    )
    names = "strategy_kill_switch(), max_drawdown(), rebalance_periodic()"
    with pytest.raises(bt.ConfigError) as err:
        bt.run_portfolio(portfolio, None, None)
    msg = str(err.value)
    assert f"does not apply {names}:" in msg
    assert "Remove these calls from the Portfolio: the result is the same without them." in msg


@pytest.mark.parametrize("ask", [
    lambda p: p.max_drawdown(None),
    lambda p: p.max_drawdown(float("nan")),
    lambda p: p.rebalance_periodic(1.5),
    lambda p: p.rebalance_periodic(0),
    lambda p: p.strategy_kill_switch("nobody", 10.0),
], ids=["none", "nan", "fraction", "zero", "unknown-strategy"])
def test_the_refusal_does_not_depend_on_the_value(ask):
    with pytest.raises(bt.ConfigError, match="does not apply"):
        bt.run_portfolio(ask(_portfolio()), None, None)


@pytest.mark.parametrize("name", SETTINGS)
def test_the_engine_refuses_it_too(name, store):
    """A definition that reaches the engine without this package's check."""
    portfolio = SETTINGS[name](_portfolio())
    with pytest.raises(ValueError, match=f"does not apply {name}:"):
        bt._run_portfolio_native(portfolio.to_json(), _config().to_json(), store)


def test_no_rebalance_takes_the_rebalancing_back(store):
    plain = bt.run_portfolio(_portfolio(), _config(), store)
    undone = _portfolio().rebalance_periodic(30).no_rebalance()
    again = bt.run_portfolio(undone, _config(), store)
    np.testing.assert_array_equal(_curve(again), _curve(plain))


# ---------------------------------------------------------------------------
# The breakdown
# ---------------------------------------------------------------------------


def test_per_strategy_is_each_strategy_run_on_its_share(store, output):
    result = bt.run_portfolio(_portfolio(), _config(output=output), store)
    legs = result.per_strategy
    assert list(legs) == ["trend", "fade"]

    for strategy, weight in ((_trend(), 0.6), (_fade(), 0.3)):
        leg = legs[strategy.name]
        alone = bt.run(strategy, _config(CAPITAL * weight, output), store)
        assert leg["name"] == strategy.name
        assert leg["trade_count"] == alone.trade_count > 0
        np.testing.assert_array_equal(np.asarray(leg["equity_curve"]), _curve(alone))
        assert leg["final_capital"] == _curve(alone)[-1]

    total = sum(np.asarray(leg["equity_curve"]) for leg in legs.values())
    np.testing.assert_array_equal(total, _curve(result))
    assert sum(leg["trade_count"] for leg in legs.values()) == result.trade_count


def test_two_strategies_of_one_name_both_stay_in_the_breakdown(store, output):
    portfolio = (
        bt.Portfolio()
        .strategy(_trend("same"), weight=0.5)
        .strategy(_fade("same"), weight=0.2)
        .strategy(_trend("same"), weight=0.1)
    )
    result = bt.run_portfolio(portfolio, _config(output=output), store)
    legs = result.per_strategy
    assert list(legs) == ["same", "same (2)", "same (3)"]
    assert {leg["name"] for leg in legs.values()} == {"same"}
    assert [leg["equity_curve"][0].as_py() for leg in legs.values()] == [5000.0, 2000.0, 1000.0]
    total = sum(np.asarray(leg["equity_curve"]) for leg in legs.values())
    np.testing.assert_array_equal(total, _curve(result))


def test_a_run_that_is_not_a_portfolio_has_no_breakdown(store):
    assert bt.run(_trend(), _config(), store).per_strategy is None
