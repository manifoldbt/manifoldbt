"""Les colonnes numeriques en plus d'un cadre arrivent jusqu'au run.

`import_dataframe` et `from_bars` gardaient les seules colonnes du schema des
barres : une colonne `funding_rate` du cadre etait ecartee, et une
`FeeConfig(funding_rate_column="funding_rate")` disait la colonne absente et ne
comptait rien. La seule voie etait d'ajouter la colonne a la main au fichier
`.arrow` du magasin. Le contrat teste : la colonne du cadre donne le meme run que
cette voie-la, sur disque comme en memoire et depuis un Parquet, et ce qui n'est
pas un nombre (un `symbol` texte) est toujours laisse de cote sans erreur.
"""
import glob
import os

import pytest

import manifoldbt as bt
from manifoldbt.expr import col, when
from manifoldbt.indicators import close

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

H1 = bt.Interval.hours(1)
N = 192
IDX = pd.date_range("2021-01-01", periods=N, freq="1h", tz="UTC", name="timestamp")
TAUX = np.where(np.arange(N) % 8 == 0, 1e-4, 0.0)


def _barres(n=N):
    px = np.full(n, 100.0)
    return pd.DataFrame({"timestamp": IDX[:n], "open": px, "high": px * 1.002,
                         "low": px * 0.998, "close": px, "volume": np.full(n, 1000.0)})


def _chemins(tmp_path, nom):
    racine = tmp_path / nom
    racine.mkdir()
    return str(racine / "data"), str(racine / "meta.sqlite")


def _importe(tmp_path, nom, df):
    data_root, metadata_db = _chemins(tmp_path, nom)
    store = bt.import_dataframe(df, symbol="AAA", symbol_id=1, interval="1h",
                                asset_class="crypto_perp", exchange="TEST",
                                data_root=data_root, metadata_db=metadata_db)
    return store, data_root


def _fichier(data_root):
    return glob.glob(os.path.join(data_root, "**", "AAA.arrow"), recursive=True)[0]


def _lis(data_root):
    with open(_fichier(data_root), "rb") as f:
        return pa.ipc.open_file(pa.BufferReader(f.read())).read_all()


def _ajoute_a_la_main(data_root, taux):
    """La voie d'avant : la colonne ajoutee au fichier du magasin."""
    table = _lis(data_root).append_column("funding_rate", pa.array(taux, type=pa.float64()))
    with pa.ipc.new_file(_fichier(data_root), table.schema) as w:
        w.write_table(table)


def _config(funding=True):
    t0, t1 = bt.time_range("2021-01-01", "2021-01-09")
    cfg = bt.BacktestConfig(universe=[1], time_range_start=t0, time_range_end=t1,
                            initial_capital=100000.0, provider="TEST", bar_interval=H1,
                            symbol_names={"AAA": 1})
    cfg.fees = bt.FeeConfig(maker_fee_bps=0.0, taker_fee_bps=0.0,
                            funding_rate_column="funding_rate" if funding else None)
    return cfg


def _strategie():
    return bt.Strategy.create("long").signal("c", close).size(
        when(col("c") > 0, 10.0, 0.0))


def _run(store, funding=True):
    return bt.run(_strategie(), _config(funding), store)


def _sans_absence(res):
    manque = [w for w in res.warnings if "funding" in w and "missing" in w]
    assert not manque, res.warnings


@pytest.fixture
def reference(tmp_path):
    """Le run de la voie d'avant, et celui sans funding du tout."""
    store, data_root = _importe(tmp_path, "main", _barres())
    _ajoute_a_la_main(data_root, TAUX)
    sans = _run(store, funding=False).metrics["total_return"]
    res = _run(store)
    _sans_absence(res)
    assert res.metrics["total_return"] != sans, "le funding doit peser sur ce run"
    return res.metrics["total_return"]


def test_import_dataframe_garde_la_colonne_de_funding(tmp_path, reference):
    df = _barres()
    df["funding_rate"] = TAUX
    df["symbol"] = "AAA"  # du texte : laisse de cote, sans erreur
    store, data_root = _importe(tmp_path, "cadre", df)
    res = _run(store)
    _sans_absence(res)
    assert res.metrics["total_return"] == reference

    table = _lis(data_root)
    assert table.column_names[-1] == "funding_rate"
    assert "symbol" not in table.column_names
    assert table.schema.field("funding_rate").type == pa.float64()


def test_from_bars_garde_la_colonne_de_funding(reference):
    df = _barres()
    df["funding_rate"] = TAUX
    df["symbol"] = "AAA"
    store = bt.from_bars(df, "AAA", interval="1h", exchange="TEST",
                         asset_class="crypto_perp")
    res = _run(store)
    _sans_absence(res)
    assert res.metrics["total_return"] == reference


def test_un_parquet_garde_la_colonne_de_funding(tmp_path, reference):
    df = _barres()
    df["funding_rate"] = TAUX
    df["symbol"] = "AAA"
    chemin = tmp_path / "aaa.parquet"
    df.to_parquet(chemin)
    store = bt.from_bars(str(chemin), "AAA", interval="1h", exchange="TEST",
                         asset_class="crypto_perp")
    res = _run(store)
    _sans_absence(res)
    assert res.metrics["total_return"] == reference


def test_polars_garde_la_colonne_de_funding(tmp_path, reference):
    pl = pytest.importorskip("polars")
    df = _barres()
    df["funding_rate"] = TAUX
    store, _ = _importe(tmp_path, "polars", pl.from_pandas(df))
    assert _run(store).metrics["total_return"] == reference


def test_une_strategie_lit_la_colonne_par_son_nom(tmp_path):
    df = _barres()
    df["regime"] = np.where(np.arange(N) < N // 2, 0.0, 1.0)
    store, _ = _importe(tmp_path, "regime", df)
    strat = bt.Strategy.create("r").signal("r", col("regime")).size(
        when(col("r") > 0.5, 10.0, 0.0))
    t = bt.run(strat, _config(funding=False), store).trades_df(backend="pandas")
    assert len(t)
    premier = pd.Timestamp(t["execution_timestamp"].iloc[0])
    assert premier >= IDX[N // 2]


def test_types_gardes_et_ecartes(tmp_path):
    df = _barres()
    df["entier"] = np.arange(N, dtype=np.int64)
    df["avec_trous"] = np.where(np.arange(N) % 5 == 0, np.nan, 1.0)
    df["drapeau"] = np.arange(N) % 2 == 0
    df["categorie"] = pd.Categorical(["a", "b"] * (N // 2))
    df["quand"] = IDX
    _, data_root = _importe(tmp_path, "types", df)
    table = _lis(data_root)
    assert table.column_names[16:] == ["entier", "avec_trous"]
    assert table.column("entier").to_pylist() == [float(i) for i in range(N)]
    trous = table.column("avec_trous")
    assert trous.null_count == N // 5 + (N % 5 > 0)


def test_un_cadre_relu_du_magasin_se_reimporte(tmp_path):
    """symbol_id, is_gap et gap_fill_method sont poses par l'import : un cadre
    qui les porte (relu d'un magasin) se reimporte sans erreur ni doublon."""
    df = _barres()
    df["funding_rate"] = TAUX
    _, data_root = _importe(tmp_path, "aller", df)
    relu = _lis(data_root).to_pandas()
    relu["symbol_id"] = 42
    _, data_root2 = _importe(tmp_path, "retour", relu)
    table = _lis(data_root2)
    assert table.column_names == _lis(data_root).column_names
    assert set(table.column("symbol_id").to_pylist()) == {1}
    assert table.column("funding_rate").to_pylist() == list(TAUX)


def test_reimporter_l_ohlcv_seul_garde_le_funding_stocke(tmp_path, reference):
    df = _barres()
    df["funding_rate"] = TAUX
    data_root, metadata_db = _chemins(tmp_path, "suite")
    kw = dict(symbol="AAA", symbol_id=1, interval="1h", asset_class="crypto_perp",
              exchange="TEST", data_root=data_root, metadata_db=metadata_db)
    bt.import_dataframe(df.iloc[:100], **kw)
    # La suite sans la colonne, recouvrant les vingt dernieres barres.
    store = bt.import_dataframe(_barres().iloc[80:], **kw)
    taux = _lis(data_root).column("funding_rate").to_pylist()
    assert taux[:100] == list(TAUX[:100])
    assert all(v is None for v in taux[100:])
    # Puis le funding des barres ajoutees : le run retrouve celui de reference.
    df_fin = _barres().iloc[100:].copy()
    df_fin["funding_rate"] = TAUX[100:]
    store = bt.import_dataframe(df_fin, **kw)
    assert _run(store).metrics["total_return"] == reference
