# Które lotniska w USA spóźniają się najbardziej? (temat 14)

**Autor:** Vladyslav Dovhopiatyi, nr albumu: 22757
**Przedmiot:** Big Data - mini-projekt zaliczeniowy

## Pytanie projektu

Które lotniska i linie lotnicze w USA mają największe opóźnienia odlotów i jak opóźnienia „rozlewają się”
w ciągu dnia — czy lot poranny ma mniejsze szanse na spóźnienie niż wieczorny? Miarą jest **mediana,
95. percentyl i odsetek odlotów opóźnionych ≥ 15 min** (nie średnia).

## Dane

| | |
|---|---|
| Źródło | BTS (Bureau of Transportation Statistics), *Reporting Carrier On-Time Performance*, <https://www.transtats.bts.gov> |
| Licencja | dane publiczne rządu USA (domena publiczna), klucz API nie jest potrzebny |
| Zakres | styczeń 2023 – grudzień 2024 (24 miesięczne archiwa ZIP) |
| Rozmiar | **13 926 960 rekordów** przed czyszczeniem, **13 926 938** po; ZIP-y ≈ 694 MB, końcowy Parquet ≈ 110 MB |

Folder `data/` oraz środowisko `.venv/` **nie znajdują się w repozytorium** (są pominięte w `.gitignore`) -
nie zostały dołączone do wysyłki ze względu na duży rozmiar plików. Oba elementy można łatwo odtworzyć lokalnie:

- **Środowisko (`.venv/`):** tworzy się automatycznie po uruchomieniu `uv sync` na podstawie `pyproject.toml` i `uv.lock`.
- **Surowe i przetworzone dane (`data/raw/` oraz `data/processed/`):** pobiera je `01_pozyskanie.py` bezpośrednio z BTS, a do formatu Parquet przetwarza `02_jakosc.py`.

## Uruchomienie

Wymagania: [uv](https://docs.astral.sh/uv/) i Python 3.14 (wersja jest w `.python-version`).

```bash
uv sync
uv run marimo edit notebooks/01_pozyskanie.py   # pobranie ≈ 700 MB do data/raw/ (kilkanaście minut)
uv run marimo edit notebooks/02_jakosc.py       # typy, raport jakości, Parquet → data/processed/
uv run marimo edit notebooks/03_analiza.py      # analiza, wykresy, weryfikacja, wnioski
```

Notatniki uruchamia się po kolei. Przerwane pobieranie lub konwersja wznawia się od ostatniego brakującego
miesiąca (gotowe pliki są pomijane).

## Struktura repozytorium

```text
├── pyproject.toml, .python-version, uv.lock
├── README.md
├── .gitignore                # data/, .venv/, __marimo__/
├── notebooks/
│   ├── 01_pozyskanie.py      # pobranie 24 ZIP-ów - data/raw/
│   ├── 02_jakosc.py          # typy, raport jakości przed/po, poprawki = data/processed/cleaned_flights.parquet
│   └── 03_analiza.py         # analiza (Polars lazy), weryfikacja (DuckDB SQL), wykresy (Altair), wnioski
├── data/                     # nie commitujemy
│   ├── raw/                  # ZIP-y z BTS
│   └── processed/            # Parquet
└── docs/prezentacja.pdf
```

## Przygotowanie i jakość danych

- Każdy miesiąc jest wczytywany jako tekst i **jawnie typowany** (`Date`, `Int16`, `Boolean`, `Enum` dla `Status`);
  z ponad 100 kolumn zostaje 17 potrzebnych. Wartości, których nie da się zrzutować, stają się `null`.
- **Raport „przed/po”** (braki, duplikaty, wartości spoza zakresu) jest w notatniku. Wnioski z niego:
  - dane są bardzo czyste: **0 duplikatów**, 22 nierealne opóźnienia (poza −180…3000 min), 1 lot wykonany bez `ArrDelay`;
  - braki `ArrDelay` (218 310) to w praktyce **braki strukturalne**: 184 258 lotów odwołanych + 34 051 przekierowanych + 1 defekt;
  - kolumny przyczyn opóźnień (`CarrierDelay`…) są puste w ≈ 80% wierszy, bo BTS wypełnia je tylko dla opóźnień przylotu ≥ 15 min.
- **Poprawki:** usunięcie duplikatów i rekordów niemożliwych, nierealne opóźnienia → `null`, usunięcie lotu wykonanego bez
  `ArrDelay`, godzina `2400` → `0`. Loty odwołane i przekierowane **zostają** (kolumna `Status`), żeby nie zaniżyć problemu opóźnień.
  Wpływ poprawek na wyniki jest znikomy (średnia 6,87 → 6,86 min, mediana −6 min, P95 80 min bez zmian).
- **Format:** jeden plik Parquet, kompresja `zstd`. Pomiar: zapytanie na jednym miesiącu jest ≈ 29× szybsze z Parquet niż z CSV,
  a Parquet (110 MB) jest ≈ 6× mniejszy niż ZIP-y (694 MB).

## Narzędzia i weryfikacja

Wyniki liczy **Polars lazy** (czyta tylko potrzebne kolumny z Parquet). Zestawienie dla lotnisk jest powtórzone jako
**SQL w DuckDB** na tym samym pliku: dla wszystkich 99 lotnisk (≥ 20 000 lotów) wyniki są identyczne (maksymalna różnica
< 1e-6 dla każdej miary). Czas tego samego zapytania na ≈ 14 mln wierszy: Polars lazy 0,63 s, DuckDB 0,54 s — oba narzędzia
czytają z Parquet tylko 5 potrzebnych kolumn. Wykresy (Altair) rysowane są **po agregacji**.

## Wnioski

1. **Lotniska:** najwyższy 95. percentyl opóźnienia odlotu ma **FLL (111 min)**, gdzie 29,7% odlotów jest opóźnionych ≥ 15 min;
   najlepiej wypada LIH (P95 40 min, 13,5%). Wśród 15 lotnisk z najgorszym P95 aż 5 to lotniska Florydy (FLL, PBI, MCO, MIA, RSW),
   a obok nich SJU i lotniska rejonu Nowego Jorku (EWR, JFK, HPN).
2. **Pora dnia:** rano (planowany odlot 5–9) opóźnionych jest **10,5%** odlotów, wieczorem (18–22) **30,3%** - trzy razy więcej.
   Najmniej opóźnień jest o 5–6 rano, najwięcej około 20:00. *Rekomendacja:* przy krótkiej przesiadce wybierać loty poranne.
3. **Opóźnienia się kumulują:** udział „spóźnionego samolotu” w minutach opóźnień rośnie z **22% rano do 48% wieczorem** —
   opóźniony samolot psuje kolejne rejsy, więc ryzyko narasta w ciągu dnia.
4. **Linie:** najwięcej opóźnionych odlotów ma F9 (29,3%), najmniej YX (11,2%). Ranking zależy od miary: pod względem P95
   najgorsze jest B6 (127 min), a nie F9 (117 min) — dlatego ocena linii powinna uwzględniać więcej niż jeden wskaźnik.
5. **Średnia myli:** średnie opóźnienie odlotu to 12,4 min, mediana **−2 min**, P95 81 min — typowy lot odlatuje o czasie,
   a problem tkwi w ogonie rozkładu. Najwięcej odwołań ma EWR (2,6% lotów).

**Ograniczenia:** dane z lat 2023–2024 (sezonowość, pogoda); opóźnienie przypisane lotnisku odlotu to korelacja, nie dowód
przyczyny; porównanie linii miesza różne lotniska i trasy; godziny nocne (0–4) mają mało lotów (np. ok. 1,7 tys. o 3:00),
więc ich odsetki są mniej stabilne; przyczyny opóźnień BTS podaje tylko dla opóźnień przylotu ≥ 15 min; ranking obejmuje
lotniska i linie z ≥ 20 000 lotów.

## Wykorzystanie AI

**Narzędzie:** Claude.

**Do czego:** szkice kodu notatników `02_jakosc.py` i `03_analiza.py` i `04_model.py`, poprawki mojej wersji pobierania, Konwersja pliku README z formatu .txt na format .md.

**Przykładowe polecenia:**
„Wybrałem temat 14 i już zacząłem go robić: utworzyłem folder projektu, plik w Pythonie i próbowałem pobrać dane. Oto mój kod — jeśli trzeba, popraw go i powiedz mi, co robić dalej.”
„Przygotuj teraz notatnik 02_jakosc. Oto moja ostateczna wersja 01_pozyskanie.”
„Oto moje 02 i 01, przygotuj teraz 03.”

**Weryfikacja:** wyniki analizy sprawdziłem drugą techniką (SQL w DuckDB vs Polars — zgodność dla wszystkich 99 lotnisk).
