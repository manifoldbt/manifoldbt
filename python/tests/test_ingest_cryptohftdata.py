"""CryptoHFTData through `bt.ingest`, `bt.ingest_trades` and `bt.ingest_book`:
what the venue rules out is refused before the network.

On CryptoHFTData a symbol is `<venue>/<symbol>`, and the venue says what the
market is: spot, linear or inverse, and how deep its book was recorded. A
symbol that names no venue, a category the venue contradicts, a depth the
venue never recorded or a candle interval CryptoHFTData does not publish is
refused by name, before a request leaves and before the store holds a symbol.

No network: every request goes to a dead proxy, so a check that went missing
would end on a download error instead of reaching CryptoHFTData. What a failed
download leaves in the store is checked in test_ingest_failure_leaves_no_symbol.py.

The tape and the book are the tick layer, refused without its grant before any
of these checks: each of their tests runs on the side of the gate it needs, so
the file passes with the layer locked and unlocked.
"""
import re
import sqlite3

import pytest

import manifoldbt as bt
from manifoldbt import _grant_couvre

DAY = "2026-11-16"

# Ask the native gate itself, not the banner: a Pro licence opens neither.
_TAPE_OPEN = _grant_couvre("ticks")
_BOOK_OPEN = _grant_couvre("quotes")

tape = pytest.mark.skipif(not _TAPE_OPEN, reason="tick layer locked (the tape needs it)")
book = pytest.mark.skipif(not _BOOK_OPEN, reason="tick layer locked (the book needs it)")
tape_locked = pytest.mark.skipif(_TAPE_OPEN, reason="the tape is unlocked; nothing to refuse")
book_locked = pytest.mark.skipif(_BOOK_OPEN, reason="the book is unlocked; nothing to refuse")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    # A key also lifts the keyless pace, so a check gone missing fails on its
    # retries alone rather than waiting a second per file as well.
    monkeypatch.setenv("CRYPTOHFTDATA_API_KEY", "not-a-key")
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)


def _paths(tmp_path):
    return dict(data_root=str(tmp_path / "data"), metadata_db=str(tmp_path / "meta.sqlite"))


def _symbol_ids(tmp_path):
    db = tmp_path / "meta.sqlite"
    if not db.exists():
        return []
    with sqlite3.connect(db) as conn:
        return [row[0] for row in conn.execute("SELECT id FROM symbols ORDER BY id")]


def _bars(tmp_path, symbol, provider="cryptohftdata", **kwargs):
    return bt.ingest(provider=provider, symbol=symbol, symbol_id=1,
                     start=f"{DAY}T00:00:00Z", end="2026-11-17T00:00:00Z",
                     progress=False, **kwargs, **_paths(tmp_path))


def _tape(tmp_path, symbol, provider="cryptohftdata", **kwargs):
    return bt.ingest_trades(provider, symbol, symbol_id=1, start=DAY, end=DAY,
                            progress=False, **kwargs, **_paths(tmp_path))


def _book(tmp_path, symbol, provider="cryptohftdata", **kwargs):
    return bt.ingest_book(provider, symbol, symbol_id=1, start=DAY, end=DAY,
                          progress=False, **kwargs, **_paths(tmp_path))


def _refused_before_the_store(tmp_path):
    """Nothing written: no store directory, no metadata, no symbol."""
    assert not (tmp_path / "data").exists()
    assert _symbol_ids(tmp_path) == []


# A symbol that names no market, and the words the refusal names it with.
BAD_SYMBOLS = [
    pytest.param("BTCUSDT", "names no venue; write '<venue>/<symbol>'", id="no-venue"),
    pytest.param("nasdaq/AAPL", "unknown venue 'nasdaq'", id="unknown-venue"),
    pytest.param("binance_spot/", "names no symbol", id="no-symbol"),
]

# A category the venue and the contract contradict: (symbol, category, market).
WRONG_CATEGORIES = [
    pytest.param("binance_spot/BTCUSDT", "linear", "spot", id="spot-as-linear"),
    pytest.param("binance_spot/BTCUSDT", "inverse", "spot", id="spot-as-inverse"),
    pytest.param("binance_futures/BTCUSDT", "inverse", "linear", id="linear-as-inverse"),
    pytest.param("okx_futures/BTC-USD-SWAP", "linear", "inverse", id="inverse-as-linear"),
]


def _wrong_category(symbol, category, market):
    return re.escape(
        f'"{symbol}" is a {market} market on cryptohftdata, got category="{category}"'
    )


# ---------------------------------------------------------------------------
# Bars: free on every tier, no gate in front.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("symbol,words", BAD_SYMBOLS)
def test_bars_of_a_symbol_naming_no_market_are_refused(tmp_path, symbol, words):
    with pytest.raises(ValueError, match=re.escape(words)):
        _bars(tmp_path, symbol)
    _refused_before_the_store(tmp_path)


def test_an_unknown_venue_is_refused_with_the_venues_there_are(tmp_path):
    with pytest.raises(ValueError, match="unknown venue") as err:
        _bars(tmp_path, "nasdaq/AAPL")
    for venue in ("binance_futures", "okx_spot", "hyperliquid_futures", "lighter", "aster_futures"):
        assert venue in str(err.value)


@pytest.mark.parametrize("interval", ["1s", "30m", "2h"])
def test_an_interval_cryptohftdata_does_not_publish_is_refused(tmp_path, interval):
    """The engine reads these intervals, CryptoHFTData publishes none of them:
    refused by the provider before it asks for the candle manifest."""
    with pytest.raises(
        ValueError, match=re.escape("cryptohftdata serves 1m, 3m, 5m, 15m, 1h, 4h, 6h and 1d candles")
    ):
        _bars(tmp_path, "binance_futures/BTCUSDT", interval=interval)
    assert _symbol_ids(tmp_path) == []


def test_the_unknown_provider_error_of_bars_lists_cryptohftdata(tmp_path):
    with pytest.raises(ValueError, match=r"unknown provider 'nope'\. Available: .*\bcryptohftdata\b"):
        _bars(tmp_path, "binance_futures/BTCUSDT", provider="nope")
    _refused_before_the_store(tmp_path)


# ---------------------------------------------------------------------------
# Tape: the tick layer.
# ---------------------------------------------------------------------------

@tape
@pytest.mark.parametrize("symbol,words", BAD_SYMBOLS)
def test_a_tape_of_a_symbol_naming_no_market_is_refused(tmp_path, symbol, words):
    with pytest.raises(ValueError, match=re.escape(words)):
        _tape(tmp_path, symbol)
    _refused_before_the_store(tmp_path)


@tape
@pytest.mark.parametrize("symbol,category,market", WRONG_CATEGORIES)
def test_a_tape_under_a_category_the_venue_contradicts_is_refused(tmp_path, symbol, category, market):
    with pytest.raises(ValueError, match=_wrong_category(symbol, category, market)):
        _tape(tmp_path, symbol, category=category)
    _refused_before_the_store(tmp_path)


@tape
def test_a_perp_tape_is_not_stored_as_spot(tmp_path):
    with pytest.raises(
        ValueError,
        match=re.escape("a linear contract is a perpetual: asset_class must be 'crypto_perp' or left out"),
    ):
        _tape(tmp_path, "binance_futures/BTCUSDT", asset_class="crypto_spot")
    _refused_before_the_store(tmp_path)


@tape
def test_a_tape_takes_no_cache_dir_and_no_dataset(tmp_path):
    with pytest.raises(ValueError, match=re.escape('"cryptohftdata" is read straight from the venue')):
        _tape(tmp_path, "binance_futures/BTCUSDT", cache_dir=str(tmp_path / "cache"))
    with pytest.raises(ValueError, match=re.escape('"cryptohftdata" takes none')):
        _tape(tmp_path, "binance_futures/BTCUSDT", dataset="crypto/perps")
    _refused_before_the_store(tmp_path)


@tape
def test_the_unknown_provider_error_of_a_tape_lists_cryptohftdata(tmp_path):
    # The tape opens the store before it builds the provider: the store is
    # there, the symbol is not.
    with pytest.raises(ValueError, match=r"unknown provider 'nope'\. Available: .*\bcryptohftdata\b"):
        _tape(tmp_path, "BTCUSDT", provider="nope")
    assert _symbol_ids(tmp_path) == []


@tape_locked
def test_without_the_layer_a_tape_is_refused_by_the_gate_first(tmp_path):
    """The licence answers before the symbol is read."""
    with pytest.raises(PermissionError, match="is a Researcher feature"):
        _tape(tmp_path, "nasdaq/AAPL")
    _refused_before_the_store(tmp_path)


# ---------------------------------------------------------------------------
# Book: the tick layer.
# ---------------------------------------------------------------------------

@book
@pytest.mark.parametrize("symbol,words", BAD_SYMBOLS)
def test_a_book_of_a_symbol_naming_no_market_is_refused(tmp_path, symbol, words):
    with pytest.raises(ValueError, match=re.escape(words)):
        _book(tmp_path, symbol)
    _refused_before_the_store(tmp_path)


@book
@pytest.mark.parametrize("symbol,category,market", WRONG_CATEGORIES)
def test_a_book_under_a_category_the_venue_contradicts_is_refused(tmp_path, symbol, category, market):
    with pytest.raises(ValueError, match=_wrong_category(symbol, category, market)):
        _book(tmp_path, symbol, category=category)
    _refused_before_the_store(tmp_path)


@book
@pytest.mark.parametrize("symbol,levels,deepest", [
    # Hyperliquid is recorded as 20-level snapshots.
    pytest.param("hyperliquid_futures/BTC", 21, 20, id="hyperliquid-21"),
    pytest.param("hyperliquid_futures/BTC", 0, 20, id="hyperliquid-0"),
    # Bybit as its 50-level stream, under either name of its futures venue.
    pytest.param("bybit_futures/BTCUSDT", 51, 50, id="bybit-futures-51"),
    pytest.param("bybit_spot/BTCUSDT", 51, 50, id="bybit-spot-51"),
    # A venue recorded whole: as deep as a store keeps.
    pytest.param("binance_futures/BTCUSDT", 501, 500, id="binance-501"),
    pytest.param("binance_futures/BTCUSDT", 0, 500, id="binance-0"),
])
def test_a_depth_the_venue_never_recorded_is_refused(tmp_path, symbol, levels, deepest):
    with pytest.raises(ValueError, match=re.escape(
        f"levels must be between 1 and {deepest} for {symbol} on cryptohftdata, got {levels}"
    )):
        _book(tmp_path, symbol, levels=levels)
    _refused_before_the_store(tmp_path)


@book
def test_a_book_takes_no_cache_dir(tmp_path):
    with pytest.raises(ValueError, match=re.escape("cryptohftdata is read straight from its API")):
        _book(tmp_path, "binance_futures/BTCUSDT", cache_dir=str(tmp_path / "cache"))
    _refused_before_the_store(tmp_path)


@book
def test_the_unknown_provider_error_of_a_book_lists_cryptohftdata(tmp_path):
    with pytest.raises(ValueError, match=re.escape("'cryptohftdata' (free, key optional)")):
        _book(tmp_path, "BTCUSDT", provider="nope")
    _refused_before_the_store(tmp_path)


@book_locked
def test_without_the_layer_a_book_is_refused_by_the_gate_first(tmp_path):
    """The licence answers before the depth is read."""
    with pytest.raises(PermissionError, match="is a Researcher feature"):
        _book(tmp_path, "hyperliquid_futures/BTC", levels=0)
    _refused_before_the_store(tmp_path)


# ── a day still being recorded, and a book that cannot be rebuilt ────────────


def _today():
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


@tape
def test_a_tape_of_the_day_still_being_recorded_is_refused(tmp_path):
    """Stored now, today would hold the hours published so far and read as a
    whole day ever after."""
    today = _today()
    with pytest.raises(ValueError, match="not complete yet"):
        bt.ingest_trades("cryptohftdata", "binance_futures/BTCUSDT", symbol_id=1,
                         start=today, end=today, progress=False, **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []


@book
def test_a_book_of_the_day_still_being_recorded_is_refused(tmp_path):
    today = _today()
    with pytest.raises(ValueError, match="not complete yet"):
        bt.ingest_book("cryptohftdata", "binance_futures/BTCUSDT", symbol_id=1,
                       start=today, end=today, progress=False, **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []


@book
def test_a_kraken_spot_book_is_refused_before_the_store(tmp_path):
    """Recorded as updates without a snapshot: there is no book to start from."""
    with pytest.raises(ValueError, match="without a snapshot"):
        _book(tmp_path, "kraken_spot/XBT_USD")
    _refused_before_the_store(tmp_path)


@tape
def test_a_lighter_pair_is_a_spot_market(tmp_path):
    """`lighter/ETH_USDC` is the spot pair, `lighter/ETH` the perpetual."""
    with pytest.raises(ValueError, match=re.escape("is a spot market on cryptohftdata")):
        _tape(tmp_path, "lighter/ETH_USDC", category="linear")
    with pytest.raises(ValueError, match=re.escape("is a linear market on cryptohftdata")):
        _tape(tmp_path, "lighter/ETH", category="inverse")
