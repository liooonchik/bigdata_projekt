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
    01.Pozyskanie danych - opóźnienia lotów w USA;
    Temat 14: Które lotniska w USA spóźniają się najbardziej?;
    Źródło: BTS
    """)
    return


@app.cell
def _():
    import shutil
    import time
    import urllib.request
    import zipfile
    from pathlib import Path

    RAW_DIR = Path("data/raw")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 24 miesiące: 14 mln rekordów
    MONTHS = [(y, m) for y in (2023, 2024) for m in range(1, 13)]

    URL = (
        "https://www.transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
    )
    return MONTHS, RAW_DIR, URL, shutil, time, urllib, zipfile


@app.cell
def _(RAW_DIR, URL, shutil, time, urllib, zipfile):
    def zip_path(year: int, month: int):
        return RAW_DIR / f"flights_{year}_{month:02d}.zip"


    def download(year: int, month: int, retries: int = 3):
        """Pobiera jeden ZIP strumieniowo (bez wczytywania całości do RAM).
        Zapis do pliku .part i dopiero potem zmiana nazwy - przerwane pobieranie
        nie zostawi uszkodzonego ZIP-a, który następny start uznałby za gotowy."""
        target = zip_path(year, month)
        if target.exists() and zipfile.is_zipfile(target):
            return target, "już był"
        part = target.with_suffix(".part")
        req = urllib.request.Request(
            URL.format(y=year, m=month),
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        for attempt in range(1, retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f)
                if not zipfile.is_zipfile(part):
                    raise ValueError("pobrany plik nie jest poprawnym ZIP-em")
                part.replace(target)
                return target, "pobrany"
            except Exception as e:
                print(f"  [{year}-{month:02d}] próba {attempt}/{retries} nieudana: {e}", flush=True)
                time.sleep(5 * attempt)
        return None, "błąd"

    return download, zip_path


@app.cell
def _(MONTHS, download, mo, time):
    failed = []
    with mo.status.progress_bar(
        total=len(MONTHS), title="Dane BTS", subtitle="start…"
    ) as _bar:
        for _y, _m in MONTHS:
            _t0 = time.perf_counter()
            _bar.update(title=f"{_y}-{_m:02d}", subtitle="pobieranie ZIP…", increment=0)
            print(f"[{_y}-{_m:02d}] pobieranie…", flush=True)
            _path, _status = download(_y, _m)
            if _path is None:
                failed.append((_y, _m))
                print(f"[{_y}-{_m:02d}] BŁĄD pobierania", flush=True)
            else:
                print(f"[{_y}-{_m:02d}] {_status} ({time.perf_counter() - _t0:.0f} s)", flush=True)
            _bar.update(increment=1)

    print("Niepobrane miesiące:", failed or "brak")
    return (failed,)


@app.cell
def _(MONTHS, failed, mo, zip_path):
    _sizes = {(y, m): zip_path(y, m).stat().st_size for y, m in MONTHS if zip_path(y, m).exists()}
    _total_mb = sum(_sizes.values()) / 1e6
    _rows = "\n".join(f"| {y}-{m:02d} | {s / 1e6:,.1f} MB |" for (y, m), s in _sizes.items())
    mo.md(f"""
    ## Podsumowanie pobrania

    - plików ZIP w `data/raw/`: **{len(_sizes)} / {len(MONTHS)}**
    - łączny rozmiar: **{_total_mb:,.0f} MB**
    - brakujące miesiące: **{failed or 'brak'}**
    {'' if not failed else '- uruchom komórkę ponownie pobierze się tylko to, czego brakuje'}

    | miesiąc | rozmiar ZIP |
    |---|---|
    {_rows}
    """)
    return


@app.cell
def _(MONTHS, mo, zip_path, zipfile):
    _first = next((zip_path(y, m) for y, m in MONTHS if zip_path(y, m).exists()), None)
    if _first is None:
        _out = mo.md("_Brak pobranych plików — nie ma czego sprawdzić._")
    else:
        with zipfile.ZipFile(_first) as _z:
            _name = next(n for n in _z.namelist() if n.lower().endswith(".csv"))
            with _z.open(_name) as _f:
                _cols = [c.strip('"') for c in _f.readline().decode("utf-8-sig").strip().split(",") if c.strip('"')]
        _out = mo.md(
            f"""
    ## Kontrola struktury
    Archiwum `{_first.name}` zawiera `{_name}` z **{len(_cols)} kolumnami**.
    Pierwsze kolumny: `{'`, `'.join(_cols[:8])}` …
    """
        )
    _out
    return


if __name__ == "__main__":
    app.run()
