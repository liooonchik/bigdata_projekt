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
    # 02 · Jakość danych - opóźnienia lotów w USA

    1. ZIP: Parquet z **jawnymi typami** (błędne wartości = `null`).
    2. Raport jakości **przed**: braki, duplikaty, wartości spoza zakresu.
    3. Poprawki (każda policzona): usuwamy duplikaty i rekordy niemożliwe, nierealne opóźnienia = `null`,
       usuwamy lot wykonany bez `ArrDelay`. Loty odwołane i przekierowane **zostają** (kolumna `Status`).
    4. Raport **po**, wpływ poprawek na wyniki, zapis `data/processed/cleaned_flights.parquet`.
    """)
    return


@app.cell
def _():
    import time
    import zipfile
    from datetime import date
    from pathlib import Path

    import polars as pl

    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    COLS = ["FlightDate", "DayOfWeek", "Reporting_Airline", "Flight_Number_Reporting_Airline",
            "Origin", "Dest", "CRSDepTime", "DepTime", "DepDelay", "ArrDelay", "Cancelled",
            "Diverted", "Distance", "CarrierDelay", "WeatherDelay", "NASDelay", "LateAircraftDelay"]
    RENAME = {"Reporting_Airline": "Airline", "Flight_Number_Reporting_Airline": "FlightNumber"}
    INT_COLS = ["DayOfWeek", "FlightNumber", "CRSDepTime", "DepTime", "DepDelay", "ArrDelay",
                "Distance", "CarrierDelay", "WeatherDelay", "NASDelay", "LateAircraftDelay"]
    return COLS, INT_COLS, PROCESSED_DIR, RAW_DIR, RENAME, date, pl, time, zipfile


@app.cell
def _(COLS, INT_COLS, PROCESSED_DIR, RAW_DIR, RENAME, mo, pl, time, zipfile):
    def zip_to_parquet(zip_path, parquet_path):
        if parquet_path.exists():
            return "już był"
        with zipfile.ZipFile(zip_path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            data = z.read(name)
        df = pl.read_csv(data, infer_schema_length=0, columns=COLS).rename(RENAME)
        df = df.with_columns(
            pl.col("FlightDate").str.to_date("%Y-%m-%d", strict=False),
            *[pl.col(c).cast(pl.Float64, strict=False).cast(pl.Int16, strict=False) for c in INT_COLS],
            *[pl.col(c).cast(pl.Float64, strict=False) == 1 for c in ("Cancelled", "Diverted")],
        )
        df.write_parquet(parquet_path, compression="zstd")
        return "skonwertowany"


    _zips = sorted(RAW_DIR.glob("flights_*.zip"))
    mo.stop(not _zips, mo.md("⚠️ Brak plików ZIP w `data/raw/`. Najpierw uruchom `01_pozyskanie.py`."))
    for _z in mo.status.progress_bar(_zips, title="ZIP → Parquet"):
        _t0 = time.perf_counter()
        print(f"{_z.stem}: start…", flush=True)
        _status = zip_to_parquet(_z, PROCESSED_DIR / f"{_z.stem}.parquet")
        print(f"{_z.stem}: {_status} ({time.perf_counter() - _t0:.0f} s)", flush=True)
    CONVERTED = True
    return (CONVERTED,)


@app.cell
def _(date, pl):
    KEY = ["FlightDate", "Airline", "FlightNumber", "Origin", "Dest", "CRSDepTime"]
    OPERATED = ~pl.col("Cancelled").fill_null(False) & ~pl.col("Diverted").fill_null(False)

    CHECKS = {
        "FlightDate brak lub poza 2023–2024": pl.col("FlightDate").is_null()
        | ~pl.col("FlightDate").is_between(date(2023, 1, 1), date(2024, 12, 31)),
        "CRSDepTime niemożliwy (poza 0–2400, minuty ≥ 60)": ~pl.col("CRSDepTime").is_between(0, 2400)
        | (pl.col("CRSDepTime") % 100 >= 60),
        "Distance ≤ 0 lub brak": pl.col("Distance").is_null() | (pl.col("Distance") <= 0),
        "DepDelay/ArrDelay poza [-180; 3000] min": ~pl.col("DepDelay").is_between(-180, 3000)
        | ~pl.col("ArrDelay").is_between(-180, 3000),
        "Lot wykonany bez ArrDelay": OPERATED & pl.col("ArrDelay").is_null(),
    }
    DROP = list(CHECKS)[:3]


    def quality(lf):
        checks = (lf.select([e.fill_null(False).sum().alias(k) for k, e in CHECKS.items()])
                  .collect(engine="streaming").row(0, named=True))
        dups = (lf.group_by(KEY).len().filter(pl.col("len") > 1)
                .select((pl.col("len") - 1).sum()).collect(engine="streaming").item())
        return {"Liczba rekordów": lf.select(pl.len()).collect().item(),
                "Duplikaty (wg klucza lotu)": dups or 0, **checks}

    return CHECKS, DROP, KEY, OPERATED, quality


@app.cell
def _(CONVERTED, PROCESSED_DIR, mo, pl, quality):
    assert CONVERTED
    typed_lf = pl.scan_parquet(PROCESSED_DIR / "flights_*.parquet")  # lazy: bez ładowania do RAM
    before = quality(typed_lf)
    _n = before["Liczba rekordów"]

    _nulls = (typed_lf.select(pl.all().null_count()).collect()
              .unpivot(variable_name="kolumna", value_name="braki")
              .with_columns((pl.col("braki") / _n * 100).round(2).alias("% wierszy"))
              .filter(pl.col("braki") > 0).sort("braki", descending=True))
    _c, _d, _a = pl.col("Cancelled").fill_null(False), pl.col("Diverted").fill_null(False), pl.col("ArrDelay").is_null()
    _arr = typed_lf.select((_a & _c).sum().alias("odwołany (oczekiwane)"),
                           (_a & _d & ~_c).sum().alias("przekierowany (oczekiwane)"),
                           (_a & ~_c & ~_d).sum().alias("wykonany (DEFEKT)")).collect()

    mo.vstack([
        mo.md(f"## Raport jakości — PRZED\n**Liczba rekordów: {_n:,}** "
              f"{' (≥ 10 mln)' if _n >= 10_000_000 else ' za mało'}\n\n"
              "### Braki per kolumna\nOdwołany lot nie ma `DepTime`; kolumny `…Delay` BTS wypełnia tylko dla spóźnień ≥ 15 min."),
        _nulls,
        mo.md("### Braki `ArrDelay` — normalne czy defekt?"), _arr,
        mo.md("### Duplikaty i wartości spoza zakresu"),
        pl.DataFrame({"kontrola": list(before)[1:], "wiersze": list(before.values())[1:]}),
    ])
    return before, typed_lf


@app.cell
def _(CHECKS, DROP, KEY, OPERATED, PROCESSED_DIR, pl, typed_lf):
    final_path = PROCESSED_DIR / "cleaned_flights.parquet"

    cleaned_lf = (
        typed_lf
        .unique(subset=KEY, keep="any")                                                   # R1 duplikaty
        .filter(~pl.any_horizontal([CHECKS[n].fill_null(False) for n in DROP]))           # R2 rekordy niemożliwe
        .with_columns([pl.when(pl.col(c).is_between(-180, 3000)).then(pl.col(c)).otherwise(None).alias(c)
                       for c in ("DepDelay", "ArrDelay")])                                # R3 nierealne opóźnienia = null
        .filter(~(OPERATED & pl.col("ArrDelay").is_null()))                               # R4 wykonany bez ArrDelay
        .with_columns(
            pl.when(pl.col("CRSDepTime") == 2400).then(0).otherwise(pl.col("CRSDepTime"))
            .cast(pl.Int16).alias("CRSDepTime"),                                          # R5 północ: 2400 = 0
            # Status zamiast kasowania odwołanych lotów
            pl.when(pl.col("Cancelled").fill_null(False)).then(pl.lit("cancelled"))
            .when(pl.col("Diverted").fill_null(False)).then(pl.lit("diverted"))
            .otherwise(pl.lit("operated")).cast(pl.Enum(["operated", "cancelled", "diverted"])).alias("Status"),
        )
    )

    if not final_path.exists():  # zapis do .tmp, żeby przerwanie nie zostawiło uszkodzonego pliku
        _tmp = final_path.with_suffix(".tmp")
        cleaned_lf.sink_parquet(_tmp, compression="zstd", compression_level=3)
        _tmp.replace(final_path)
    final_lf = pl.scan_parquet(final_path)
    return final_lf, final_path


@app.cell
def _(OPERATED, before, final_lf, mo, pl, quality, typed_lf):
    after = quality(final_lf)

    def _stats(lf, label):  # mediana i P95, a nie sama średnia
        return lf.filter(OPERATED).select(
            pl.lit(label).alias("zbiór"),
            pl.col("ArrDelay").mean().round(2).alias("średnia [min]"),
            pl.col("ArrDelay").median().alias("mediana [min]"),
            pl.col("ArrDelay").quantile(0.95).alias("P95 [min]"),
        ).collect(engine="streaming")

    mo.vstack([
        mo.md("## Raport jakości — PO (przed vs po)\nWszystkie kontrole powinny mieć po = 0."),
        pl.DataFrame({"miara": list(before), "przed": list(before.values()), "po": list(after.values())}),
        mo.md("### Wpływ poprawek na wyniki (opóźnienie przylotu, loty wykonane)"),
        pl.concat([_stats(typed_lf, "przed"), _stats(final_lf, "po")]),
    ])
    return (after,)


@app.cell
def _(PROCESSED_DIR, RAW_DIR, after, final_path, mo, pl, time, zipfile):
    # Pomiar (O7): to samo zapytanie na jednym miesiącu = z ZIP/CSV vs z Parquet
    _zip = sorted(RAW_DIR.glob("flights_*.zip"))[0]
    _pq = PROCESSED_DIR / f"{_zip.stem}.parquet"

    _t = time.perf_counter()
    with zipfile.ZipFile(_zip) as _z:
        _data = _z.read(next(n for n in _z.namelist() if n.lower().endswith(".csv")))
    pl.read_csv(_data, infer_schema_length=0, columns=["Origin", "ArrDelay"]) \
        .group_by("Origin").agg(pl.col("ArrDelay").cast(pl.Float64, strict=False).median())
    _t_csv = time.perf_counter() - _t

    _t = time.perf_counter()
    pl.scan_parquet(_pq).group_by("Origin").agg(pl.col("ArrDelay").median()).collect()
    _t_pq = time.perf_counter() - _t

    _zip_mb = sum(p.stat().st_size for p in RAW_DIR.glob("flights_*.zip")) / 1e6
    _final_mb = final_path.stat().st_size / 1e6

    mo.md(f"""
    ## Pomiar i wybór formatu (O5, O7)

    | pomiar | wynik |
    |---|---|
    | 1 miesiąc, zapytanie z ZIP/CSV vs z Parquet | **{_t_csv:.2f} s** vs **{_t_pq:.2f} s** ({_t_csv / _t_pq:.0f}× szybciej) |
    | rozmiar: ZIP-y z BTS vs końcowy Parquet | **{_zip_mb:,.0f} MB** vs **{_final_mb:,.0f} MB** |

    **Wybór:** jeden plik Parquet z kompresją `zstd`. Format kolumnowy czyta tylko potrzebne kolumny i nie parsuje
    tekstu. Jeden plik wystarcza (≈ {_final_mb:,.0f} MB), więc partycjonowanie nie jest potrzebne.

    **Do karty postępu (Lab 7):** rekordów po czyszczeniu: **{after['Liczba rekordów']:,}**, rozmiar: **{_final_mb:,.0f} MB**.
    """)
    return


if __name__ == "__main__":
    app.run()