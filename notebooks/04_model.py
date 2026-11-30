import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # 04 · Model: czy lot odleci z opóźnieniem ≥ 15 min? (element dodatkowy)

    **Cel:** przewidzieć **przed odlotem**, czy lot będzie opóźniony ≥ 15 min (`DepDelay ≥ 15`).
    Model ma sens tylko wtedy, gdy używa wyłącznie informacji znanych w momencie planowania lotu.

    - **Cechy (bez wycieku):** godzina planowanego odlotu, dzień tygodnia, miesiąc, dystans, lotnisko odlotu, lotnisko
      przylotu, linia. **Nie używamy** `DepTime`, `ArrDelay` ani przyczyn opóźnień — to informacje z przyszłości.
    - **Podział po czasie:** trening na **2023**, test na **2024** (nie losowo — losowy podział „podglądałby” przyszłość).
    - **Model:** `HistGradientBoostingClassifier` (scikit-learn), kategorie obsługiwane natywnie.
    - **Metryki:** ROC-AUC, PR-AUC (średnia precyzja), Brier score, kalibracja i „lift” w górnym decylu,
      porównane z prostym **modelem bazowym** (odsetek opóźnień wg godziny odlotu z 2023).

    Wymaga biblioteki: `uv add scikit-learn`.
    """)
    return


@app.cell
def _(mo):
    import time
    from pathlib import Path

    import altair as alt
    import numpy as np
    import polars as pl

    DATA = Path("data/processed/cleaned_flights.parquet")
    mo.stop(not DATA.exists(), mo.md("⚠️ Brak `cleaned_flights.parquet`. Najpierw uruchom `02_jakosc.py`."))

    TRAIN_YEAR, TEST_YEAR = 2023, 2024
    TRAIN_N, TEST_N = 1_000_000, 2_000_000  # próbki losowe z każdego roku (szybszy trening i predykcja)
    SEED = 42
    FEATURES = ["godzina", "dzien_tyg", "miesiac", "dystans", "Origin", "Dest", "Airline"]
    CATEGORICAL = ["Origin", "Dest", "Airline"]
    return (
        CATEGORICAL,
        DATA,
        FEATURES,
        SEED,
        TEST_N,
        TEST_YEAR,
        TRAIN_N,
        TRAIN_YEAR,
        alt,
        np,
        pl,
        time,
    )


@app.cell
def _(
    CATEGORICAL,
    DATA,
    FEATURES,
    SEED,
    TEST_N,
    TEST_YEAR,
    TRAIN_N,
    TRAIN_YEAR,
    mo,
    pl,
):
    _base = (
        pl.scan_parquet(DATA)
        .filter((pl.col("Status") == "operated") & pl.col("DepDelay").is_not_null())
        .select(
            pl.col("FlightDate").dt.year().alias("rok"),
            (pl.col("DepDelay") >= 15).cast(pl.Int8).alias("y"),
            (pl.col("CRSDepTime") // 100).cast(pl.Int8).alias("godzina"),
            pl.col("DayOfWeek").cast(pl.Int8).alias("dzien_tyg"),
            pl.col("FlightDate").dt.month().cast(pl.Int8).alias("miesiac"),
            pl.col("Distance").cast(pl.Int16).alias("dystans"),
            pl.col("Origin"), pl.col("Dest"), pl.col("Airline").cast(pl.String),
        )
    )
    train_all = _base.filter(pl.col("rok") == TRAIN_YEAR).collect(engine="streaming")
    test_all = _base.filter(pl.col("rok") == TEST_YEAR).collect(engine="streaming")
    mo.stop(train_all.is_empty() or test_all.is_empty(), mo.md("⚠️ Brak danych dla roku treningowego lub testowego."))

    # Kategorie → liczby wyłącznie na podstawie TRENINGU: 200 największych lotnisk, reszta = 0
    # (HistGradientBoosting dopuszcza maks. 255 kategorii)
    def _codes(col, n):
        top = train_all[col].value_counts(sort=True).head(n)[col].to_list()
        mapping = {v: i + 1 for i, v in enumerate(top)}
        return pl.col(col).replace_strict(mapping, default=0, return_dtype=pl.Int16).alias(col)

    _enc = [_codes("Origin", 200), _codes("Dest", 200), _codes("Airline", 30)]
    train = train_all.sample(n=min(TRAIN_N, train_all.height), seed=SEED)
    test = test_all.sample(n=min(TEST_N, test_all.height), seed=SEED)

    X_train = train.with_columns(_enc).select(FEATURES).to_numpy()
    y_train = train["y"].to_numpy()
    X_test = test.with_columns(_enc).select(FEATURES).to_numpy()
    y_test = test["y"].to_numpy()
    CAT_IDX = [FEATURES.index(c) for c in CATEGORICAL]

    # Model bazowy: odsetek opóźnień wg godziny odlotu, policzony na CAŁYM roku treningowym
    _rates = train_all.group_by("godzina").agg(pl.col("y").mean().alias("p"))
    base_rate = float(train_all["y"].mean())
    p_hour = (
        test.select("godzina").join(_rates, on="godzina", how="left")
        .select(pl.col("p").fill_null(base_rate)).to_numpy().ravel()
    )

    mo.md(f"""
    ## Dane do modelu
    | | rok | lotów (wykonanych) | próbka | odsetek opóźnień ≥ 15 min |
    |---|---|---|---|---|
    | trening | {TRAIN_YEAR} | {train_all.height:,} | {len(y_train):,} | {y_train.mean() * 100:.1f}% |
    | test | {TEST_YEAR} | {test_all.height:,} | {len(y_test):,} | {y_test.mean() * 100:.1f}% |

    Klasy są niezrównoważone (opóźnienie to mniejszość lotów), więc **sama dokładność (accuracy) byłaby myląca**:
    model „zawsze punktualny” miałby {100 - y_test.mean() * 100:.1f}% trafień i zero wartości.
    """)
    return CAT_IDX, X_test, X_train, base_rate, p_hour, y_test, y_train


@app.cell
def _(CAT_IDX, X_train, mo, time, y_train):
    from sklearn.ensemble import HistGradientBoostingClassifier

    _t = time.perf_counter()
    with mo.status.spinner(title="Trening modelu na danych z roku treningowego…"):
        model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, categorical_features=CAT_IDX,
            early_stopping=True, validation_fraction=0.1, random_state=0,
        ).fit(X_train, y_train)
    train_seconds = time.perf_counter() - _t
    mo.md(f"Model wytrenowany w **{train_seconds:.0f} s** ({model.n_iter_} iteracji; zatrzymanie wczesne na wydzielonej części treningu).")
    return (model,)


@app.cell
def _(X_test, base_rate, mo, model, np, p_hour, pl, y_test):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    p_model = model.predict_proba(X_test)[:, 1]
    _p0 = np.full(len(y_test), base_rate)
    metrics = pl.DataFrame({
        "model": ["stała (zawsze średni odsetek)", "bazowy: odsetek wg godziny", "gradient boosting"],
        "ROC-AUC": [roc_auc_score(y_test, _p0), roc_auc_score(y_test, p_hour), roc_auc_score(y_test, p_model)],
        "PR-AUC": [average_precision_score(y_test, _p0), average_precision_score(y_test, p_hour), average_precision_score(y_test, p_model)],
        "Brier (niższy = lepszy)": [brier_score_loss(y_test, _p0), brier_score_loss(y_test, p_hour), brier_score_loss(y_test, p_model)],
    }).with_columns(pl.col(pl.Float64).round(4))

    # Kalibracja i lift: dzielimy loty testowe na 10 grup wg przewidzianego ryzyka
    _order = np.argsort(-p_model)
    _rows = []
    for _i, _idx in enumerate(np.array_split(_order, 10), start=1):
        _rows.append({"decyl ryzyka (1 = najwyższe)": _i, "średnie przewidziane [%]": round(p_model[_idx].mean() * 100, 1),
                      "faktycznie opóźnionych [%]": round(y_test[_idx].mean() * 100, 1), "lotów": len(_idx)})
    deciles = pl.DataFrame(_rows)
    lift = deciles["faktycznie opóźnionych [%]"][0] / (y_test.mean() * 100)

    mo.vstack([
        mo.md("## Wyniki na roku testowym (dane, których model nie widział)"),
        metrics,
        mo.md(f"""
    **Kalibracja i lift:** jeśli kolumny „przewidziane” i „faktyczne” są zbliżone, prawdopodobieństwa modelu można
    brać dosłownie. W górnym decylu opóźnionych jest **{deciles['faktycznie opóźnionych [%]'][0]:.1f}%** lotów, czyli
    **{lift:.1f}×** więcej niż średnio ({y_test.mean() * 100:.1f}%)."""),
        deciles,
    ])
    return lift, metrics, p_model


@app.cell
def _(FEATURES, X_test, alt, mo, model, np, p_hour, p_model, pl, y_test):
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_curve

    def _curve(p, name):
        f, t, _ = roc_curve(y_test, p)
        idx = np.unique(np.linspace(0, len(f) - 1, 150).astype(int))
        return [{"fpr": float(f[i]), "tpr": float(t[i]), "model": name} for i in idx]

    _roc = alt.Chart(alt.Data(values=_curve(p_model, "gradient boosting") + _curve(p_hour, "bazowy: wg godziny") +
                              [{"fpr": 0.0, "tpr": 0.0, "model": "losowy"}, {"fpr": 1.0, "tpr": 1.0, "model": "losowy"}])).mark_line().encode(
        x=alt.X("fpr:Q", title="Odsetek fałszywych alarmów (FPR)"), y=alt.Y("tpr:Q", title="Odsetek wykrytych opóźnień (TPR)"),
        color=alt.Color("model:N", title="Model"), order="fpr:Q",
    ).properties(title="Krzywa ROC na roku testowym", width=380, height=300)

    # Ważność cech: o ile spada AUC, gdy losowo przemieszamy jedną cechę (na 100 tys. lotów testowych)
    _idx = np.random.default_rng(0).choice(len(y_test), size=min(100_000, len(y_test)), replace=False)
    _pi = permutation_importance(model, X_test[_idx], y_test[_idx], scoring="roc_auc", n_repeats=3, random_state=0)
    importance = pl.DataFrame({"cecha": FEATURES, "spadek_auc": _pi.importances_mean}).sort("spadek_auc", descending=True)
    _imp = alt.Chart(alt.Data(values=importance.to_dicts())).mark_bar().encode(
        x=alt.X("spadek_auc:Q", title="Spadek ROC-AUC po przemieszaniu cechy"), y=alt.Y("cecha:N", sort="-x", title="Cecha"),
        tooltip=["cecha:N", "spadek_auc:Q"],
    ).properties(title="Które cechy są najważniejsze?", width=380, height=300)

    mo.vstack([mo.md("## Wykresy"), mo.hstack([_roc, _imp])])
    return (importance,)


@app.cell
def _(importance, lift, metrics, mo, y_test, y_train):
    _m = metrics.to_dicts()
    _base, _gb = _m[1], _m[2]
    _top = importance.row(0, named=True)["cecha"]
    _gain = _gb["ROC-AUC"] - _base["ROC-AUC"]
    if _gain > 0.01:
        _verdict = (f"Model jest **lepszy** od prostego punktu odniesienia: ROC-AUC {_gb['ROC-AUC']:.3f} wobec "
                    f"{_base['ROC-AUC']:.3f} dla modelu „tylko godzina”")
    elif _gain > 0:
        _verdict = (f"Model jest **tylko nieznacznie lepszy** od punktu odniesienia: ROC-AUC {_gb['ROC-AUC']:.3f} wobec "
                    f"{_base['ROC-AUC']:.3f} — dodatkowe cechy dają niewiele ponad samą godzinę odlotu")
    else:
        _verdict = (f"Model **nie jest lepszy** od punktu odniesienia: ROC-AUC {_gb['ROC-AUC']:.3f} wobec "
                    f"{_base['ROC-AUC']:.3f} dla modelu „tylko godzina” — dodatkowe cechy nic nie wniosły")
    mo.md(f"""
    ## Wnioski z modelu

    1. {_verdict}; PR-AUC {_gb['PR-AUC']:.3f} wobec {_base['PR-AUC']:.3f} (model losowy ma PR-AUC równe odsetkowi
       opóźnień, {y_test.mean():.3f}). Test jest na **kolejnym roku**, więc to uczciwa ocena „na przyszłość”.
    2. **Najsilniejsza cecha:** `{_top}` (największy spadek ROC-AUC po jej przemieszaniu). Porównaj z wnioskami z `03_analiza.py`.
    3. **Zastosowanie:** w górnym decylu ryzyka opóźnionych jest {lift:.1f}× więcej lotów niż średnio — model nadaje się do
       *rankingu ryzyka* (np. ostrzeżenie przy krótkiej przesiadce), a nie do pewnych przewidywań pojedynczego lotu.

    ### Ograniczenia
    - To nadal **korelacje z harmonogramu**: model nie zna pogody ani stanu poprzedniego lotu tego samego samolotu
      (opóźniony samolot to największa przyczyna kumulacji — jej dodanie wymagałoby numeru ogonowego i łańcucha lotów).
    - Trening na losowej próbce {len(y_train):,} lotów z roku treningowego; wynik na {len(y_test):,} lotach z roku testowego (ziarno 42).
    - 200 największych lotnisk to osobne kategorie, pozostałe łączone w jedną.
    - Model nie jest dostrojony (domyślne hiperparametry) — to demonstracja metody, a nie system produkcyjny.
    """)
    return


if __name__ == "__main__":
    app.run()
