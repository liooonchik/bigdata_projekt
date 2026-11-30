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
    # 03 · Analiza - które lotniska w USA spóźniają się najbardziej?

    **Pytanie:** które lotniska i linie mają największe opóźnienia odlotu i jak opóźnienia
    „rozlewają się” w ciągu dnia (czy lot rano ma mniejsze szanse na spóźnienie niż wieczorem)?

    **Miary:** mediana, 95. percentyl (P95) i odsetek odlotów opóźnionych ≥ 15 min — **nie średnia**,
    bo kilka lotów z wielogodzinnym opóźnieniem zawyża ją, a typowy lot odlatuje punktualnie.
    Opóźnienie odlotu (`DepDelay`) przypisujemy lotnisku odlotu (`Origin`); statystyki liczymy tylko
    dla lotów wykonanych, a odwołania liczymy osobno.

    **Narzędzia:** Polars lazy (wyniki) + DuckDB SQL na tym samym pliku Parquet (weryfikacja drugą techniką).
    Dane: `data/processed/cleaned_flights.parquet` z `02_jakosc.py`.
    """)
    return


@app.cell
def _(mo):
    import time
    from pathlib import Path

    import altair as alt
    import duckdb
    import polars as pl

    DATA = Path("data/processed/cleaned_flights.parquet")
    mo.stop(not DATA.exists(), mo.md("⚠️ Brak `cleaned_flights.parquet`."))

    flights = pl.scan_parquet(DATA)  # lazy: zapytania czytają tylko potrzebne kolumny
    OPERATED = pl.col("Status") == "operated"
    MIN_FLIGHTS = 20_000  # ranking tylko dla lotnisk/linii z ≥ 20 tys. lotów (mniejsze mają zbyt szumiące P95)
    HOUR = (pl.col("CRSDepTime") // 100).alias("godzina")  # godzina PLANOWANEGO odlotu


    def to_chart(df):  # Altair dostaje już zagregowane, małe dane
        return alt.Chart(alt.Data(values=df.to_dicts()))

    return DATA, HOUR, MIN_FLIGHTS, OPERATED, alt, duckdb, flights, pl, time, to_chart


@app.cell
def _(MIN_FLIGHTS, OPERATED, alt, flights, mo, pl, time, to_chart):
    _t = time.perf_counter()
    airports = (
        flights.group_by("Origin")
        .agg(
            pl.len().alias("loty"),
            (pl.col("Cancelled").cast(pl.Float64).mean() * 100).alias("anulowane_pct"),
            pl.col("DepDelay").filter(OPERATED).median().alias("mediana_min"),
            pl.col("DepDelay").filter(OPERATED).quantile(0.95, interpolation="linear").alias("p95_min"),
            ((pl.col("DepDelay").filter(OPERATED) >= 15).mean() * 100).alias("opoznione15_pct"),
        )
        .filter(pl.col("loty") >= MIN_FLIGHTS)
        .sort("p95_min", descending=True)
        .collect(engine="streaming")
    )
    t_polars = time.perf_counter() - _t

    _show = airports.with_columns(pl.col(pl.Float64).round(2))
    _chart = (
        to_chart(_show.head(15))
        .mark_bar()
        .encode(
            x=alt.X("p95_min:Q", title="95. percentyl opóźnienia odlotu [min]"),
            y=alt.Y("Origin:N", sort="-x", title="Lotnisko"),
            tooltip=["Origin:N", "loty:Q", "mediana_min:Q", "p95_min:Q", "opoznione15_pct:Q", "anulowane_pct:Q"],
        )
        .properties(title="15 lotnisk z najgorszym P95 opóźnienia odlotu (≥ 20 tys. lotów)", width=520)
    )
    mo.vstack([
        mo.md(
            "## 1. Lotniska\nKolumny: `loty`, `anulowane_pct` (% odwołań), `mediana_min`, `p95_min`, "
            "`opoznione15_pct` (% odlotów opóźnionych ≥ 15 min). Sortowanie po P95."
        ),
        _chart,
        _show,
    ])
    return airports, t_polars


@app.cell
def _(HOUR, OPERATED, alt, flights, mo, pl, to_chart):
    hourly = (
        flights.filter(OPERATED & pl.col("DepDelay").is_not_null())
        .group_by(HOUR)
        .agg(
            pl.len().alias("loty"),
            pl.col("DepDelay").median().alias("mediana_min"),
            pl.col("DepDelay").quantile(0.95, interpolation="linear").alias("p95_min"),
            ((pl.col("DepDelay") >= 15).mean() * 100).alias("opoznione15_pct"),
        )
        .sort("godzina")
        .collect(engine="streaming")
        .with_columns(pl.col(pl.Float64).round(2))
    )
    _chart = (
        to_chart(hourly)
        .mark_bar()
        .encode(
            x=alt.X("godzina:O", title="Godzina planowanego odlotu"),
            y=alt.Y("opoznione15_pct:Q", title="Odloty opóźnione ≥ 15 min [%]"),
            tooltip=["godzina:O", "loty:Q", "mediana_min:Q", "p95_min:Q", "opoznione15_pct:Q"],
        )
        .properties(title="Szansa na spóźnienie rośnie w ciągu dnia?", width=520)
    )
    mo.vstack([
        mo.md("## 2. „Rozlewanie” opóźnień w ciągu dnia\nWszystkie lotniska razem, loty wykonane."),
        _chart,
        hourly,
    ])
    return (hourly,)


@app.cell
def _(HOUR, alt, flights, mo, pl, to_chart):
    # Przyczyny BTS podaje tylko dla opóźnień przylotu ≥ 15 min (poza nimi null)
    _causes = {
        "CarrierDelay": "Przewoźnik", "WeatherDelay": "Pogoda",
        "NASDelay": "System lotniczy (NAS)", "LateAircraftDelay": "Spóźniony samolot",
    }
    causes = (
        flights.filter(pl.col("CarrierDelay").is_not_null())
        .group_by(HOUR)
        .agg([pl.col(c).sum().alias(n) for c, n in _causes.items()])
        .collect(engine="streaming")
        .unpivot(index="godzina", variable_name="przyczyna", value_name="minuty")
        .with_columns((pl.col("minuty") / pl.col("minuty").sum().over("godzina") * 100).alias("udzial_pct"))
        .sort("godzina")
    )
    _chart = (
        to_chart(causes.with_columns(pl.col("udzial_pct").round(2)))
        .mark_bar()
        .encode(
            x=alt.X("godzina:O", title="Godzina planowanego odlotu"),
            y=alt.Y("udzial_pct:Q", title="Udział w minutach opóźnień [%]"),
            color=alt.Color("przyczyna:N", title="Przyczyna"),
            tooltip=["godzina:O", "przyczyna:N", "udzial_pct:Q"],
        )
        .properties(title="Skąd się biorą opóźnienia: udział przyczyn wg godziny", width=520)
    )
    mo.vstack([
        mo.md("## 3. Przyczyny opóźnień\nJeśli „Spóźniony samolot” rośnie wieczorem, opóźnienia **kumulują się** w sieci."),
        _chart,
    ])
    return (causes,)


@app.cell
def _(MIN_FLIGHTS, OPERATED, alt, flights, mo, pl, to_chart):
    airlines = (
        flights.group_by(pl.col("Airline").cast(pl.String))
        .agg(
            pl.len().alias("loty"),
            pl.col("DepDelay").filter(OPERATED).median().alias("mediana_min"),
            pl.col("DepDelay").filter(OPERATED).quantile(0.95, interpolation="linear").alias("p95_min"),
            ((pl.col("DepDelay").filter(OPERATED) >= 15).mean() * 100).alias("opoznione15_pct"),
        )
        .filter(pl.col("loty") >= MIN_FLIGHTS)
        .sort("opoznione15_pct", descending=True)
        .collect(engine="streaming")
        .with_columns(pl.col(pl.Float64).round(2))
    )
    _chart = (
        to_chart(airlines)
        .mark_bar()
        .encode(
            x=alt.X("opoznione15_pct:Q", title="Odloty opóźnione ≥ 15 min [%]"),
            y=alt.Y("Airline:N", sort="-x", title="Linia (kod IATA)"),
            tooltip=["Airline:N", "loty:Q", "mediana_min:Q", "p95_min:Q", "opoznione15_pct:Q"],
        )
        .properties(title="Linie lotnicze: odsetek opóźnionych odlotów", width=520)
    )
    mo.vstack([mo.md("## 4. Linie lotnicze"), _chart, airlines])
    return (airlines,)


@app.cell
def _(DATA, MIN_FLIGHTS, airports, duckdb, mo, pl, t_polars, time):
    # Weryfikacja drugą techniką: to samo zapytanie jako SQL w DuckDB na pliku Parquet
    _sql = f"""
    SELECT Origin,
           count(*) AS loty,
           avg(CAST(Cancelled AS INTEGER)) * 100 AS anulowane_pct,
           median(DepDelay) FILTER (WHERE Status = 'operated') AS mediana_min,
           quantile_cont(DepDelay, 0.95) FILTER (WHERE Status = 'operated') AS p95_min,
           avg(CAST(DepDelay >= 15 AS INTEGER)) FILTER (WHERE Status = 'operated') * 100 AS opoznione15_pct
    FROM read_parquet('{DATA.as_posix()}')
    GROUP BY Origin
    HAVING count(*) >= {MIN_FLIGHTS}
    """
    _t = time.perf_counter()
    _res = duckdb.sql(_sql)
    _duck = pl.DataFrame(_res.fetchall(), schema=_res.columns, orient="row")
    t_duck = time.perf_counter() - _t

    _cmp = airports.join(_duck, on="Origin", suffix="_sql")
    _metrics = ["loty", "anulowane_pct", "mediana_min", "p95_min", "opoznione15_pct"]
    _diffs = {
        m: _cmp.select((pl.col(m).cast(pl.Float64) - pl.col(f"{m}_sql").cast(pl.Float64)).abs().max()).item()
        for m in _metrics
    }
    _ok = airports.height == _duck.height == _cmp.height and all(d < 1e-6 for d in _diffs.values())
    mo.vstack([
        mo.md(f"""
    ## Weryfikacja: Polars vs DuckDB (SQL)
    Lotnisk w Polars: **{airports.height}**, w DuckDB: **{_duck.height}** → po złączeniu: **{_cmp.height}**.
    {'✅ **Wyniki zgodne** (maksymalna różnica < 1e-6 dla wszystkich miar).' if _ok else '❌ **Wyniki się różnią — sprawdź zapytania!**'}

    | miara | max. różnica |
    |---|---|
    """ + "\n".join(f"| {k} | {v:.2e} |" for k, v in _diffs.items()) + f"""

    **Pomiar czasu** tego samego zapytania na 14 mln wierszy: Polars lazy **{t_polars:.2f} s**, DuckDB **{t_duck:.2f} s**.
    Oba narzędzia czytają tylko 5 potrzebnych kolumn z Parquet, bez ładowania całości do pamięci.
    """),
    ])
    return


@app.cell
def _(MIN_FLIGHTS, OPERATED, airlines, airports, causes, flights, hourly, mo, pl):
    def _delayed_share(lo, hi):  # ważony liczbą lotów odsetek opóźnionych w godzinach lo–hi
        d = hourly.filter(pl.col("godzina").is_between(lo, hi))
        return (d["loty"] * d["opoznione15_pct"]).sum() / d["loty"].sum()


    def _late_aircraft(lo, hi):  # udział „Spóźnionego samolotu” w minutach opóźnień
        d = causes.filter(pl.col("godzina").is_between(lo, hi))
        return d.filter(pl.col("przyczyna") == "Spóźniony samolot")["minuty"].sum() / d["minuty"].sum() * 100


    _all = flights.filter(OPERATED).select(
        pl.col("DepDelay").mean().alias("srednia"),
        pl.col("DepDelay").median().alias("mediana"),
        pl.col("DepDelay").quantile(0.95, interpolation="linear").alias("p95"),
    ).collect().row(0, named=True)

    _w, _b = airports.row(0, named=True), airports.row(-1, named=True)
    _cancel = airports.sort("anulowane_pct", descending=True).row(0, named=True)
    _aw, _ab = airlines.row(0, named=True), airlines.row(-1, named=True)
    _morning, _evening = _delayed_share(5, 9), _delayed_share(18, 22)
    _la_m, _la_e = _late_aircraft(5, 9), _late_aircraft(18, 22)
    _safer = "Rano jest bezpieczniej niż wieczorem" if _morning < _evening else "Wieczorem jest bezpieczniej niż rano"
    _trend = "Opóźnienia się kumulują" if _la_e > _la_m else "Opóźnienia się nie kumulują w ciągu dnia"

    mo.md(f"""
    ## Wnioski dla decydenta

    1. **Najgorsze lotnisko to {_w['Origin']}:** P95 opóźnienia odlotu {_w['p95_min']:.0f} min i {_w['opoznione15_pct']:.1f}% odlotów
       opóźnionych ≥ 15 min; najlepsze (spośród ≥ {MIN_FLIGHTS:,} lotów) to {_b['Origin']}: P95 {_b['p95_min']:.0f} min, {_b['opoznione15_pct']:.1f}%.
    2. **{_safer}:** w godz. 5–9 opóźnionych jest {_morning:.1f}% odlotów, w godz. 18–22 — {_evening:.1f}%.
       *Rekomendacja:* przy krótkiej przesiadce wybieraj pory dnia z mniejszym odsetkiem opóźnień (wykres 2).
    3. **{_trend}:** udział „spóźnionego samolotu” w minutach opóźnień wynosi {_la_m:.0f}% rano (5–9) i
       {_la_e:.0f}% wieczorem (18–22); wysoki udział oznacza, że spóźniony samolot psuje kolejne rejsy.
    4. **Linie:** najwięcej opóźnionych odlotów ma {_aw['Airline']} ({_aw['opoznione15_pct']:.1f}%), najmniej {_ab['Airline']} ({_ab['opoznione15_pct']:.1f}%).
    5. **Średnia myli:** średnie opóźnienie odlotu to {_all['srednia']:.1f} min, mediana {_all['mediana']:.0f} min, P95 {_all['p95']:.0f} min —
       rozbieżność mediany i P95 pokazuje ogon rozkładu (rzadkie, bardzo duże opóźnienia), którego średnia nie oddaje. Najwięcej odwołań ma {_cancel['Origin']} ({_cancel['anulowane_pct']:.1f}%).

    ### Ograniczenia
    - Dane z lat 2023–2024; wnioski nie muszą dotyczyć innych okresów (sezonowość, pogoda).
    - Opóźnienie przypisujemy lotnisku odlotu, ale wpływ na nie mają też linia, trasa i pogoda — to korelacje, nie dowód przyczyny.
    - Porównanie linii miesza różne lotniska i trasy (linia latająca z trudnych lotnisk wypada gorzej).
    - Przyczyny opóźnień BTS podaje tylko dla opóźnień przylotu ≥ 15 min; kategorię „bezpieczeństwo” pominięto (marginalna).
    - Ranking obejmuje lotniska i linie z ≥ {MIN_FLIGHTS:,} lotów; mniejsze mają zbyt niestabilne percentyle.
    """)
    return


if __name__ == "__main__":
    app.run()