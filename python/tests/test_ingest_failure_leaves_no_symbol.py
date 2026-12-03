"""An ingest that fails before storing anything leaves no symbol behind.

A store keeps a ticker under one id. An ingest refused by the venue (a bad
key, a network down, an unknown ticker) used to register the ticker under the
id it was asked for anyway, and the next ingest of that ticker under another
id was refused for data that was never stored.

No network: every request goes to a dead proxy, so each download below fails
the way a refused one does. An ingest that stored a day before failing keeps
its symbol: the day is on disk and filed under it.
"""
import datetime as dt
import json
import os
import sqlite3
import zipfile

import pytest

import manifoldbt as bt

DAY = "2026-08-25"


def _tick_layer_unlocked():
    """Probe the gate, not the banner: a Pro licence does not open this."""
    from manifoldbt._native import py_attach_quotes_arrays

    try:
        py_attach_quotes_arrays("", "", 1, [], [], [])
    except PermissionError:
        return False
    except Exception:
        return True
    return True


tick_layer = pytest.mark.skipif(
    not _tick_layer_unlocked(),
    reason="tick layer locked (runs in the engine's own debug builds)",
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    # CryptoHFTData needs no key; one set here also lifts its keyless pace of
    # a file a second, so its downloads fail on their retries alone.
    for var in ("MARKET_HISTORY_KEY", "OXARCHIVE_API_KEY", "MASSIVE_API_KEY", "CRYPTOHFTDATA_API_KEY"):
        monkeypatch.setenv(var, "not-a-key")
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


def _mapped_ids(tmp_path):
    db = tmp_path / "meta.sqlite"
    if not db.exists():
        return []
    with sqlite3.connect(db) as conn:
        return [row[0] for row in conn.execute("SELECT symbol_id FROM symbol_mappings")]


def _symbol(provider):
    """BTCUSDT's perpetual as the provider names it: CryptoHFTData puts the
    venue first."""
    return {"cryptohftdata": "binance_futures/BTCUSDT"}.get(provider, "BTCUSDT")


@pytest.mark.parametrize("provider,kwargs", [
    ("markethistory", dict(dataset="crypto/perps")),
    ("binance", dict()),
    ("cryptohftdata", dict()),
])
def test_bars_refused_by_the_venue_register_nothing(tmp_path, provider, kwargs):
    with pytest.raises(Exception):
        bt.ingest(provider=provider, symbol=_symbol(provider), symbol_id=1,
                  start="2024-01-01T00:00:00Z", end="2024-01-02T00:00:00Z",
                  progress=False, **kwargs, **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []
    assert _mapped_ids(tmp_path) == []
    # The same ticker under another id fails on the download again, not on
    # the id the first attempt was given.
    with pytest.raises(Exception) as err:
        bt.ingest(provider=provider, symbol=_symbol(provider), symbol_id=5,
                  start="2024-01-01T00:00:00Z", end="2024-01-02T00:00:00Z",
                  progress=False, **kwargs, **_paths(tmp_path))
    assert "symbol_id" not in str(err.value)


@tick_layer
@pytest.mark.parametrize("provider", ["markethistory", "bybit", "cryptohftdata"])
def test_a_tape_refused_by_the_venue_registers_nothing(tmp_path, provider):
    with pytest.raises(Exception):
        bt.ingest_trades(provider, _symbol(provider), symbol_id=1, start=DAY, end=DAY,
                         category="linear", **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []
    with pytest.raises(Exception) as err:
        bt.ingest_trades(provider, _symbol(provider), symbol_id=5, start=DAY, end=DAY,
                         category="linear", **_paths(tmp_path))
    assert "symbol_id" not in str(err.value)


@tick_layer
@pytest.mark.parametrize("provider,symbol", [
    ("markethistory", "BTCUSDT"),
    ("bybit", "BTCUSDT"),
    ("0xarchive", "BTC"),
    ("cryptohftdata", "binance_futures/BTCUSDT"),
])
def test_a_book_refused_by_the_venue_registers_nothing(tmp_path, provider, symbol):
    with pytest.raises(Exception):
        bt.ingest_book(provider, symbol, symbol_id=1, start=DAY, end=DAY,
                       category="linear", **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []
    assert _mapped_ids(tmp_path) == []


@tick_layer
def test_an_order_by_order_ingest_refused_by_the_vendor_registers_nothing(tmp_path):
    with pytest.raises(Exception):
        bt.ingest_mbo(symbols={"AAPL": 1, "QQQ": 2}, date=DAY, provider="markethistory",
                      **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == []
    assert _mapped_ids(tmp_path) == []


def _ms(day, second):
    midnight = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
    return int(midnight.timestamp() * 1000) + int(second * 1000)


def _cached_book_day(cache_dir, symbol, day):
    """One day of Bybit linear book, cached under the name Bybit gives it."""
    lines = [
        json.dumps({
            "topic": f"orderbook.200.{symbol}", "type": "snapshot", "ts": _ms(day, 1),
            "data": {"s": symbol, "b": [["100.0", "1.5"]], "a": [["100.5", "3.0"]]},
        }),
    ]
    os.makedirs(os.path.join(cache_dir, "linear"), exist_ok=True)
    path = os.path.join(cache_dir, "linear", f"{day}_{symbol}_ob200.data.zip")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{day}_{symbol}_ob200.data", "\n".join(lines))


@tick_layer
def test_a_book_that_stored_a_day_keeps_its_symbol(tmp_path):
    """The first day is in the cache and stored; the second needs the
    network and fails. The stored day is filed under the symbol, which
    stays."""
    cache = str(tmp_path / "cache")
    _cached_book_day(cache, "TESTUSDT", "2026-08-25")
    with pytest.raises(Exception):
        bt.ingest_book("bybit", "TESTUSDT", symbol_id=3, start="2026-08-25",
                       end="2026-08-26", category="linear", levels=3,
                       cache_dir=cache, **_paths(tmp_path))
    assert _symbol_ids(tmp_path) == [3]
