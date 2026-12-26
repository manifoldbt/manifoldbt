"""``ExecutionConfig(rebalance=...)``: positions brought back to a target that
has not moved, from a calendar, from a band, or from both.

The engine rule itself is tested in ``crates/bt-core/tests/rebalancement.rs``
against a reference simulation. This file holds the Python side: what the
setting accepts and refuses, that it reaches ``run``, the sweeps, the execution
grid and the portfolios, and the same numbers from a few lines of numpy."""

import json

import numpy as np
import pandas as pd
import pytest

import manifoldbt as mbt
from manifoldbt.helpers import Interval

CAPITAL = 100_000.0
N = 200
DATES = pd.date_range("2024-01-01", periods=N, freq="D", tz="UTC")


def _paths(symbols=("AAA", "BBB")):
    rng = np.random.default_rng(7)
    steps = rng.normal(0.001, 0.03, size=(N, len(symbols)))
    return {s: 100.0 * np.exp(np.cumsum(steps[:, i])) for i, s in enumerate(symbols)}


def _store(paths):
    return mbt.from_bars(
        {
            symbol: pd.DataFrame(
                {
                    "timestamp": DATES,
                    "open": close,
                    "high": close * 1.001,
                    "low": close * 0.999,
                    "close": close,
                    "volume": 1e9,
                }
            )
            for symbol, close in paths.items()
        },
        interval="1d",
    )


def _config(symbols, rebalance=None, **execution):
    start, end = mbt.time_range("2024-01-01", "2024-12-31")
    return mbt.BacktestConfig(
        universe=list(symbols),
        time_range_start=start,
        time_range_end=end,
        bar_interval=Interval.days(1),
        initial_capital=CAPITAL,
        execution=mbt.ExecutionConfig(
            signal_delay=1, max_position_pct=10.0, rebalance=rebalance, **execution
        ),
    )


def _constant(weight=0.4):
    return mbt.Strategy.create("constant").signal("w", mbt.lit(weight)).size(mbt.col("w"))


def _reference(paths, weight, dates=None, band=None):
    """Orders of a constant-weight book: decided on a close, filled on the
    next one. Returns the rows that trade and the final equity."""
    close = np.column_stack(list(paths.values()))
    cash, held, rows = CAPITAL, np.zeros(close.shape[1]), []
    for row in range(1, len(close)):
        seen = cash + held @ close[row - 1]
        out = band is None or np.any(np.abs(weight - held * close[row - 1] / seen) > band)
        if row == 1 or ((dates is None or dates[row - 1]) and out):
            wanted = weight * (cash + held @ close[row]) / close[row]
            cash -= (wanted - held) @ close[row]
            held = wanted
            rows.append(row)
    return rows, cash + held @ close[-1]


def _months():
    number = DATES.year * 12 + DATES.month
    return np.r_[False, number[1:] != number[:-1]]


def _rows(result):
    t = result.trades_df(backend="pandas")
    days = (pd.to_datetime(t["execution_timestamp"], utc=True) - DATES[0]).dt.days
    return sorted(set(days))


# ------------------------------------------------------------------ the rule


def test_a_constant_target_sends_one_order_without_the_setting():
    paths = _paths()
    result = mbt.run(_constant(), _config(paths), _store(paths))
    assert _rows(result) == [1]


@pytest.mark.parametrize(
    "rule, dates, band",
    [
        ({"every": "month"}, _months(), None),
        ({"drift": 0.03}, None, 0.03),
        ({"every": "month", "drift": 0.03}, _months(), 0.03),
        ({"every": Interval.days(1)}, None, None),
    ],
)
def test_run_and_sweep_give_the_numbers_of_the_reference(rule, dates, band):
    paths = _paths()
    store, config = _store(paths), _config(paths, rule)
    rows, equity = _reference(paths, 0.4, dates, band)
    result = mbt.run(_constant(), config, store)
    assert _rows(result) == rows and len(rows) > 3
    assert result.equity_curve[-1].as_py() == pytest.approx(equity, rel=1e-9)
    lite = mbt.run_sweep_lite(
        mbt.Strategy.create("constant")
        .param("w", default=0.4)
        .signal("target", mbt.param("w"))
        .size(mbt.col("target")),
        {"w": [0.2, 0.4]},
        config,
        store,
    )
    assert lite[1].final_equity == pytest.approx(equity, rel=1e-9)


def test_hold_waits_for_the_target_to_be_stated_again():
    paths = _paths(("AAA",))
    row = mbt.lit(1.0).cumsum()
    # Held from the 26th row to the 40th: the 1st of February is row 31.
    size = mbt.when((row > 25) & (row <= 40), mbt.hold(), mbt.lit(0.5))
    result = mbt.run(
        mbt.Strategy.create("hold").signal("target", size).size(mbt.col("target")),
        _config(paths, {"every": "month"}),
        _store(paths),
    )
    # The 41st value is row 40: decided there, traded on row 41.
    assert _rows(result)[:3] == [1, 41, 61]


def test_the_stop_stays_where_the_entry_put_it():
    close = np.r_[100.0, 100.0 + np.arange(20.0), 119.0 - 2.0 * np.arange(1, 30)]
    close = np.r_[close, np.full(N - len(close), close[-1])]
    paths = {"AAA": close}
    result = mbt.run(
        _constant(0.5).stop_loss(pct=5.0),
        _config(paths, {"every": Interval.days(2)}),
        _store(paths),
    )
    t = result.trades_df(backend="pandas")
    first_stop = int(np.argmax(t["exit_reason"].to_numpy() != 0))
    assert first_stop > 5
    assert t["fill_price"].iloc[first_stop] == pytest.approx(95.0)


# ------------------------------------------------- where the setting travels


def test_both_keys_are_execution_axes():
    paths = _paths()
    store = _store(paths)
    drifts, periods = [0.02, 0.05], ["month", Interval.days(5)]
    sweep = mbt.run_sweep_lite(
        _constant(),
        {},
        _config(paths, {"drift": 0.03}),
        store,
        execution_grid={"rebalance.drift": drifts, "rebalance.every": periods},
    )
    alone = [
        mbt.run(_constant(), _config(paths, {"drift": d, "every": e}), store)
        .equity_curve[-1]
        .as_py()
        for d in drifts
        for e in periods
    ]
    assert [r.final_equity for r in sweep] == pytest.approx(alone, rel=1e-9)
    assert len(set(np.round(alone, 6))) > 2


def test_the_whole_rule_is_an_axis_too():
    paths = _paths()
    store, rules = _store(paths), [{"every": "month"}, {"every": Interval.days(5), "drift": 0.02}]
    sweep = mbt.run_sweep_lite(
        _constant(), {}, _config(paths), store, execution_grid={"rebalance": rules}
    )
    alone = [mbt.run(_constant(), _config(paths, r), store).equity_curve[-1].as_py() for r in rules]
    assert [r.final_equity for r in sweep] == pytest.approx(alone, rel=1e-9)


@pytest.mark.parametrize(
    "axis, message",
    [
        ({"rebalance.drift": [0.05, 5.0]}, "between 0 and 1"),
        ({"rebalance.every": ["month", "fortnight"]}, "fortnight"),
        ({"rebalance.every": [Interval.trades()]}, "Trades"),
        ({"rebalance.drift": [None]}, "null"),
        ({"rebalance": [{"evry": "month"}]}, "evry"),
    ],
)
def test_an_axis_out_of_domain_is_refused_by_name(axis, message):
    paths = _paths()
    with pytest.raises(Exception, match=message):
        mbt.run_sweep_lite(
            _constant(), {}, _config(paths, {"drift": 0.03}), _store(paths), execution_grid=axis
        )


def test_a_full_sweep_labels_the_axis():
    paths = _paths()
    sweep = mbt.run_sweep(
        _constant(),
        {},
        _config(paths, {"drift": 0.03}),
        _store(paths),
        execution_grid={"rebalance.every": ["month", Interval.days(5)]},
    )
    table = sweep.to_df()
    column = [c for c in table.columns if "rebalance.every" in str(c)]
    assert column, list(table.columns)
    assert len(table) == 2 and str(table[column[0]].iloc[0]) == "month"


def test_each_leg_of_a_portfolio_keeps_its_own_rule():
    paths = _paths(("AAA",))
    store, config = _store(paths), _config(paths, {"every": "month"})
    alone = mbt.run(_constant(0.5), config, store).equity_curve[-1].as_py()
    portfolio = mbt.Portfolio().strategy(_constant(0.5), weight=1.0)
    result = mbt.run_portfolio(portfolio, config, store)
    assert result.equity_curve[-1].as_py() == pytest.approx(alone, rel=1e-9)


def test_absent_it_is_not_written():
    config = _config(["AAA"])
    assert "rebalance" not in config.execution.to_json_dict()
    config = _config(["AAA"], {"every": Interval.hours(4), "drift": None})
    assert config.execution.to_json_dict()["rebalance"] == {"every": {"Hours": 4}}
    json.dumps(config.execution.to_json_dict())


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "rule, error, message",
    [
        ("month", TypeError, "takes a dict"),
        ({"evry": "month"}, TypeError, "evry"),
        ({}, ValueError, "neither when nor how far"),
        ({"every": None, "drift": None}, ValueError, "neither when nor how far"),
        ({"every": "fortnight"}, ValueError, "fortnight"),
        ({"every": Interval.trades()}, ValueError, "Trades"),
        ({"every": Interval.days(0)}, ValueError, "takes a duration"),
        ({"every": 5}, ValueError, "takes a duration"),
        ({"every": ["month"]}, ValueError, "takes a duration"),
        ({"drift": 0.0}, ValueError, "between 0 and 1"),
        ({"drift": 5}, ValueError, "between 0 and 1"),
        ({"drift": float("nan")}, ValueError, "between 0 and 1"),
        ({"drift": "5%"}, TypeError, "takes a number"),
        ({"drift": True}, TypeError, "takes a number"),
    ],
)
def test_what_it_cannot_mean_is_refused(rule, error, message):
    with pytest.raises(error, match=message):
        _config(["AAA"], rule).execution.to_json_dict()


@pytest.mark.parametrize(
    "execution, message",
    [
        ({"position_sizing_mode": "Units"}, "Units"),
        ({"pyramiding": True}, "pyramiding"),
    ],
)
def test_the_settings_it_cannot_go_with(execution, message):
    paths = _paths()
    with pytest.raises(Exception, match=f"(?s)rebalance.*{message}"):
        mbt.run(_constant(), _config(paths, {"every": "month"}, **execution), _store(paths))
