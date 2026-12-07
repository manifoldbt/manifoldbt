"""The generated bars are the same on every machine.

The CPU benchmark runs on a GitHub runner and the GPU benchmark on a rented
card; the site joins their times on the digest of the data. That join only
holds if the same seed gives the same bits on every CPU. It did not while the
walk went through ``numpy.exp``: an AVX-512 runner, a runner without AVX-512
and Windows gave three digests for one seed. These tests pin the property, not
the machine: the walk is a sequential product, and the digest of the default
dataset is fixed for the numpy release in requirements-lock.txt.
"""
import numpy as np
import pytest

import data

# numpy==2.5.5 (requirements-lock.txt); identical on Linux and Windows, and
# unchanged from numpy 2.4.3.
PINNED = {20_000: "0d360424244ea1ee", 200_000: "41728ac4d4fb6c04"}


def test_the_walk_is_a_sequential_product_of_the_draws():
    rows = 5_000
    frame = data.make_ohlcv(rows)
    ret = np.random.default_rng(data.DEFAULT_SEED).normal(2e-7, 3e-4, size=rows)
    level = 1.0
    expected = []
    for r in ret:
        level *= 1.0 + r
        expected.append(100.0 * level)
    assert frame["close"].to_numpy().tobytes() == np.asarray(expected).tobytes()


def test_open_is_the_previous_close():
    frame = data.make_ohlcv(1_000)
    assert frame["open"].iloc[0] == 100.0
    assert (frame["open"].to_numpy()[1:] == frame["close"].to_numpy()[:-1]).all()


@pytest.mark.skipif(np.__version__ != "2.5.5", reason="digest pinned for numpy 2.5.5")
@pytest.mark.parametrize("rows, digest", sorted(PINNED.items()))
def test_the_digest_does_not_depend_on_the_machine(rows, digest):
    assert data.digest(data.make_ohlcv(rows)) == digest


# --------------------------------------------------------------------------- #
# The derived datasets: a cointegrated pair, a universe with a common factor
# --------------------------------------------------------------------------- #
# numpy==2.5.5, 20,000 bars. Pinned on Windows; the construction uses the same
# operations as the walk (draws, additions, multiplications, a sequential
# product), which is what makes the walk's own digest machine-independent.
PINNED_PAIR = "f7b5b7464e276678"
PINNED_UNIVERSE = "bf6bfc311a9dae32"


def test_the_first_leg_of_the_pair_is_the_single_asset_series():
    rows = 3_000
    pair = data.make_pair(rows)

    assert list(pair) == ["PAIRX", "PAIRY"]
    assert data.digest(pair["PAIRX"]) == data.digest(data.make_ohlcv(rows))


def test_the_second_leg_is_a_sequential_product_of_a_loading_and_a_spread():
    rows, loading, reversion, spread_vol = 3_000, 0.8, 0.02, 8e-4
    pair = data.make_pair(rows)
    ret_x = np.random.default_rng(data.DEFAULT_SEED).normal(2e-7, 3e-4, size=rows)
    shocks = np.random.default_rng(data.DEFAULT_SEED + 500_000).normal(0.0, spread_vol, size=rows)

    spread, level, expected = 0.0, 1.0, []
    for r, shock in zip(ret_x.tolist(), shocks.tolist()):
        previous = spread
        spread = (1.0 - reversion) * spread + shock
        level *= 1.0 + (loading * r + (spread - previous))
        expected.append(50.0 * level)

    assert pair["PAIRY"]["close"].to_numpy().tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize("frames", [data.make_pair(1_000), data.make_factor_universe(1_000, 4)])
def test_the_derived_series_have_no_gap_either(frames):
    for frame in frames.values():
        assert (frame["open"].to_numpy()[1:] == frame["close"].to_numpy()[:-1]).all()
        assert (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
        assert (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()


def test_the_spread_of_the_pair_reverts():
    """A pair that did not revert would make the workload a fee-paying walk."""
    rows = 20_000
    pair = data.make_pair(rows)
    spread = np.log(pair["PAIRY"]["close"].to_numpy()) - 0.8 * np.log(pair["PAIRX"]["close"].to_numpy())
    spread = spread - spread.mean()

    # Stationary standard deviation 8e-4 / sqrt(2 * 0.02) = 0.4%; a walk with
    # the same shocks would have wandered to 8e-4 * sqrt(20,000) = 11%.
    assert 0.002 < spread.std() < 0.01
    crossings = int((np.sign(spread[1:]) != np.sign(spread[:-1])).sum())
    assert crossings > 200


@pytest.mark.parametrize("rows", [20_000, 200_000])
def test_the_ranks_of_the_universe_have_no_tie(rows):
    """`xs_reversal` ranks ten trailing returns on the first bar of each hour.

    Two engines can only disagree on a rank if two assets share a trailing
    return, or sit closer than the arithmetic that computes it can tell apart.
    Neither happens: the smallest gap between two neighbours in the ranking is
    eight orders of magnitude above the rounding of a ratio of two doubles.
    """
    from workloads import WORKLOADS

    p = WORKLOADS["xs_reversal"].params
    frames = data.workload_frames(p, data.make_ohlcv(rows))
    close = np.column_stack([frame["close"].to_numpy() for frame in frames.values()])
    lookback = p["lookback"]
    trailing = close[lookback:] / close[:-lookback] - 1.0
    minute = (np.arange(lookback, rows) % 60) == p["rebalance_minute"]
    ranked = np.sort(trailing[minute], axis=1)

    assert len(frames) == p["assets"]
    assert len(ranked) > 100
    assert np.diff(ranked, axis=1).min() > 1e-10


def test_one_fingerprint_covers_every_series_and_its_symbol():
    pair = data.make_pair(500)
    swapped = {"PAIRX": pair["PAIRY"], "PAIRY": pair["PAIRX"]}

    assert data.digest_frames(pair) == data.digest_frames(data.make_pair(500))
    assert data.digest_frames(pair) != data.digest_frames(swapped)
    assert data.digest_frames(pair) != data.digest(pair["PAIRX"])


@pytest.mark.skipif(np.__version__ != "2.5.5", reason="digest pinned for numpy 2.5.5")
def test_the_digests_of_the_derived_datasets_are_pinned():
    assert data.digest_frames(data.make_pair(20_000)) == PINNED_PAIR
    assert data.digest_frames(data.make_factor_universe(20_000, 10)) == PINNED_UNIVERSE
