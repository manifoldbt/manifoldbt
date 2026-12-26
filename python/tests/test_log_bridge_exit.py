"""The engine's log records stop reaching Python before Python goes away.

A thread of the engine that logged after the interpreter was gone read freed
state, and a script that had printed its results ended on an access violation
(exit code 0xC0000005 on Windows). The race itself is tested in Rust
(`log_bridge.rs`), where the end of the interpreter can be staged. Here: the
exit hook is in place, it cuts the records and nothing else, and what the
script's own exit hooks log still arrives.

In subprocesses, because the bridge does not reopen.
"""
import subprocess
import sys
import textwrap

_SETUP = """
import atexit, logging, sys
import pyarrow as pa
import manifoldbt as bt

seen = []

class Keep(logging.Handler):
    def emit(self, record):
        seen.append(record.name)

logging.basicConfig(level=logging.DEBUG, handlers=[Keep()])

DAY = 86_400_000_000_000
n = 30
close = [100.0 + i % 7 for i in range(n)]
bars = pa.table({
    "timestamp": pa.array([i * DAY for i in range(n)], pa.timestamp("ns", tz="UTC")),
    "open": close, "high": [c + 1 for c in close], "low": [c - 1 for c in close],
    "close": close, "volume": [1e6] * n,
})
store = bt.from_bars(bars, symbol="A", interval="1d")
strat = bt.Strategy.create("log").signal("s", bt.lit(1.0)).size(bt.lit(0.5))
cfg = bt.BacktestConfig(universe=["A"], time_range_start=0, time_range_end=n * DAY,
                        bar_interval=bt.Interval.days(1))

def engine_records():
    seen.clear()
    result = bt.run(strat, cfg, store)
    assert result.metrics is not None
    return sum(name.startswith("bt_") for name in seen)
"""


def _python(body):
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _SETUP + textwrap.dedent(body)],
        capture_output=True, text=True, timeout=120,
    )
    return out.returncode, out.stdout.split(), out.stderr


def test_the_exit_hooks_cut_the_records_and_the_engine_still_runs():
    code, printed, err = _python("""
        before = engine_records()
        atexit._run_exitfuncs()
        print("counts", before, engine_records(), flush=True)
    """)
    assert code == 0, err
    before, after = (int(x) for x in printed[printed.index("counts") + 1:][:2])
    assert before > 0
    assert after == 0


def test_a_hook_of_the_script_still_gets_its_records():
    code, printed, err = _python("""
        atexit.register(lambda: print("counts", engine_records(), flush=True))
    """)
    assert code == 0, err
    assert int(printed[printed.index("counts") + 1]) > 0


def test_the_exit_code_of_the_script_is_kept():
    code, _, err = _python("""
        import threading
        def forever():
            while True:
                bt.run(strat, cfg, store)
        for _ in range(2):
            threading.Thread(target=forever, daemon=True).start()
        engine_records()
        sys.exit(3)
    """)
    assert code == 3, err


def test_closing_twice_is_harmless():
    code, printed, err = _python("""
        from manifoldbt._native import _close_log_bridge
        _close_log_bridge(); _close_log_bridge()
        print("counts", engine_records(), flush=True)
    """)
    assert code == 0, err
    assert int(printed[printed.index("counts") + 1]) == 0
