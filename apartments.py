# ============================================================
# PROJEKT: Analiza zależności między cenami mieszkań
#          a sytuacją społeczno-ekonomiczną
#          w największych miastach Polski
#
# ŹRÓDŁA:
# 1. Kaggle - Apartment Prices in Poland
# 2. NBP - ceny mieszkań (BaRN)
# 3. GUS - wynagrodzenia, bezrobocie, ludność
#
# ŁĄCZENIE:
# Kaggle + NBP: miasto + kwartał
# Kaggle + GUS: miasto + rok
# ============================================================


# ============================================================
# 1. IMPORT BIBLIOTEK
# ============================================================

import os
import glob
import re
import warnings
import unicodedata
import html

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

sns.set_theme(
    style="whitegrid",
    palette="tab10",
    rc={"figure.figsize": (12, 6)}
)

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)


# ============================================================
# 2. KONFIGURACJA
# ============================================================

DATA_DIR = "./data/apartments"
OUTPUT_DIR = "./output"
NBP_FILE = "./data/nbp_prices.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

GUS_DIR = "./data/gus"

GUS_FILES = {
    "avg_salary": os.path.join(
        GUS_DIR, "gus_wynagrodzenia.csv"
    ),

    "unemployment_rate": os.path.join(
        GUS_DIR, "gus_bezrobocie.csv"
    ),

    "population": os.path.join(
        GUS_DIR, "gus_ludnosc.csv"
    )
}

# Miasta występujące w obu źródłach danych

TARGET_CITIES = [
    "warszawa",
    "krakow",
    "lodz",
    "wroclaw",
    "poznan",
    "gdansk",
    "szczecin",
    "bydgoszcz",
    "lublin",
    "katowice",
    "bialystok"
]

# Jeżeli True, imputacja dotyczy wyłącznie wybranych
# zmiennych objaśniających.
# Domyślnie pozostawiamy oryginalne braki danych.

IMPUTE_FEATURES = True


# ============================================================
# 3. FUNKCJE POMOCNICZE
# ============================================================

def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def normalize_text(value):

    if pd.isna(value):
        return ""

    value = html.unescape(str(value))
    value = value.strip().lower()

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    return value


def normalize_columns(df):

    df = df.copy()

    normalized_columns = []

    for col in df.columns:

        col = normalize_text(col)

        col = col.replace(" ", "_")

        col = col.strip("_*")

        normalized_columns.append(col)

    df.columns = normalized_columns

    return df


def convert_numeric(series):

    """
    Konwertuje wartości na liczby.
    Obsługuje m.in. przecinki dziesiętne i spacje.
    """

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    values = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace("*", "", regex=False)
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(values, errors="coerce")


# ============================================================
# 4. WCZYTANIE DANYCH KAGGLE
# ============================================================


def load_apartment_data(data_dir, prefix):

    """
    Wczytuje miesięczne pliki CSV i łączy je pionowo.

    Obsługiwane formaty nazw:
    apartments_pl_2024_05.csv
    apartments_pl_2024-05.csv
    apartments_rent_pl_2024_05.csv

    Dodaje kolumnę snapshot_month w formacie datetime.
    """

    pattern = os.path.join(
        data_dir,
        f"{prefix}*.csv"
    )

    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"Nie znaleziono plików: {pattern}"
        )

    frames = []

    for file_path in files:

        filename = os.path.basename(file_path)

        # Wyodrębnienie daty z nazwy pliku.
        # Obsługiwane: YYYY_MM oraz YYYY-MM.

        match = re.search(
            r"(\d{4})[-_](\d{2})\.csv$",
            filename,
            flags=re.IGNORECASE
        )

        if not match:
            print(
                f"Pominięto plik z niepoprawną nazwą: {filename}"
            )
            continue

        year = int(match.group(1))
        month = int(match.group(2))

        if month < 1 or month > 12:
            print(
                f"Pominięto plik z niepoprawnym miesiącem: {filename}"
            )
            continue

        snapshot_month = pd.Timestamp(
            year=year,
            month=month,
            day=1
        )

        try:

            df_month = pd.read_csv(
                file_path
            )

            df_month["snapshot_month"] = snapshot_month

            frames.append(df_month)

            print(
                f"Wczytano {filename}: "
                f"{len(df_month):,} wierszy"
            )

        except Exception as error:

            print(
                f"Błąd podczas wczytywania {filename}: {error}"
            )

    if not frames:

        raise ValueError(
            f"Nie udało się wczytać żadnych plików: {pattern}"
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    print(
        f"\nŁącznie wczytano: {len(df):,} wierszy"
    )

    print(
        f"Liczba kolumn: {len(df.columns)}"
    )

    print(
        f"Zakres dat: "
        f"{df['snapshot_month'].min().strftime('%Y-%m')} - "
        f"{df['snapshot_month'].max().strftime('%Y-%m')}"
    )

    return df

# ============================================================
# 4.1 WCZYTANIE DANYCH SPRZEDAŻOWYCH I NAJMU
# ============================================================

df_sell = load_apartment_data(
    DATA_DIR,
    "apartments_pl_"
)

df_rent = load_apartment_data(
    DATA_DIR,
    "apartments_rent_pl_"
)

# ============================================================
# 5. CZYSZCZENIE DANYCH MIESZKANIOWYCH
# ============================================================

def clean_apartment_data(df):

    df = normalize_columns(df)

    required_columns = [
        "city",
        "price",
        "squaremeters",
        "snapshot_month"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Brak wymaganych kolumn Kaggle: {missing_columns}"
        )

    # --------------------------------------------------------
    # 5.1 Standaryzacja nazw miast
    # --------------------------------------------------------

    city_map = {

        "warszawa": "warszawa",
        "warsaw": "warszawa",

        "krakow": "krakow",
        "lodz": "lodz",
        "wroclaw": "wroclaw",
        "poznan": "poznan",
        "gdansk": "gdansk",
        "szczecin": "szczecin",
        "bydgoszcz": "bydgoszcz",
        "lublin": "lublin",
        "katowice": "katowice",
        "bialystok": "bialystok",
        "czestochowa": "czestochowa"
    }

    df["city"] = (
        df["city"]
        .apply(normalize_text)
        .replace(city_map)
    )

    # --------------------------------------------------------
    # 5.2 Konwersja zmiennych numerycznych
    # --------------------------------------------------------

    numeric_columns = [
        "squaremeters",
        "rooms",
        "floor",
        "floorcount",
        "buildyear",
        "latitude",
        "longitude",
        "centredistance",
        "poicount",
        "price"
    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = convert_numeric(
                df[col]
            )

    # --------------------------------------------------------
    # 5.3 Kolumny kategoryczne
    # --------------------------------------------------------

    for col in [
        "type",
        "ownership",
        "condition"
    ]:

        if col in df.columns:

            df[col] = df[col].astype("category")

    # --------------------------------------------------------
    # 5.4 Kolumny boolowskie has*
    # --------------------------------------------------------

    has_cols = [
        col for col in df.columns
        if col.startswith("has")
    ]

    for col in has_cols:

        if df[col].dtype == "object":

            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False,
                    "yes": True,
                    "no": False
                })
            )

        elif pd.api.types.is_numeric_dtype(df[col]):

            df[col] = df[col].map({
                1: True,
                0: False
            })

    # --------------------------------------------------------
    # 5.5 Usunięcie kolumn identyfikacyjnych
    # --------------------------------------------------------

    drop_columns = [
        col for col in [
            "id",
            "unnamed:_0",
            "unnamed:0"
        ]
        if col in df.columns
    ]

    df = df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 5.6 Usunięcie duplikatów
    # --------------------------------------------------------

    before = len(df)

    duplicate_columns = [
        col for col in df.columns
        if col != "snapshot_month"
    ]

    df = df.drop_duplicates(
        subset=duplicate_columns,
        keep="first"
    )

    print(
        f"Usunięto duplikaty: {before - len(df):,}"
    )

    # --------------------------------------------------------
    # 5.7 Filtrowanie miast
    # --------------------------------------------------------

    before = len(df)

    df = df[
        df["city"].isin(TARGET_CITIES)
    ].copy()

    print(
        f"Pozostawiono {len(df):,} ofert "
        f"z {len(TARGET_CITIES)} miast."
    )

    print(
        f"Usunięto ofert spoza miast docelowych: "
        f"{before - len(df):,}"
    )

    # --------------------------------------------------------
    # 5.8 Standaryzacja dat
    # --------------------------------------------------------

    df["snapshot_month"] = pd.to_datetime(
        df["snapshot_month"],
        format="%Y-%m",
        errors="coerce"
    )

    invalid_dates = df["snapshot_month"].isna().sum()

    if invalid_dates:

        print(
            f"Usunięto rekordy z niepoprawną datą: {invalid_dates}"
        )

        df = df.dropna(
            subset=["snapshot_month"]
        )

    return df, has_cols


print_section("ETAP 2: CZYSZCZENIE DANYCH MIESZKANIOWYCH")

df_clean, has_cols = clean_apartment_data(
    df_sell
)


# ============================================================
# 6. TWORZENIE ZMIENNYCH POCHODNYCH
# ============================================================

def create_derived_variables(df, has_cols):

    df = df.copy()

    # --------------------------------------------------------
    # 6.1 Cena za metr kwadratowy
    # --------------------------------------------------------

    df["price_per_sqm"] = np.where(

        (df["price"] > 0) &
        (df["squaremeters"] > 0),

        df["price"] / df["squaremeters"],

        np.nan
    )

    # --------------------------------------------------------
    # 6.2 Rok i miesiąc obserwacji
    # --------------------------------------------------------

    df["year"] = (
        df["snapshot_month"].dt.year
    )

    df["month"] = (
        df["snapshot_month"].dt.month
    )

    # --------------------------------------------------------
    # 6.3 Kwartał kalendarzowy
    # --------------------------------------------------------

    df["calendar_quarter"] = (

        df["year"].astype(str)
        + "Q"
        + df["snapshot_month"].dt.quarter.astype(str)

    )

    # --------------------------------------------------------
    # 6.4 Wiek budynku
    # --------------------------------------------------------

    if "buildyear" in df.columns:

        df["building_age"] = (
            df["year"] - df["buildyear"]
        )

        df.loc[
            (df["building_age"] < 0) |
            (df["building_age"] > 300),
            "building_age"
        ] = np.nan

    # --------------------------------------------------------
    # 6.5 Proporcja piętra
    # --------------------------------------------------------

    if {
        "floor",
        "floorcount"
    }.issubset(df.columns):

        df["floor_ratio"] = np.where(

            df["floorcount"] > 0,

            df["floor"] / df["floorcount"],

            np.nan
        )

    # --------------------------------------------------------
    # 6.6 Logarytmy cen
    # --------------------------------------------------------

    df["log_price"] = np.where(

        df["price"] > 0,

        np.log(df["price"]),

        np.nan
    )

    df["log_price_per_sqm"] = np.where(

        df["price_per_sqm"] > 0,

        np.log(df["price_per_sqm"]),

        np.nan
    )

    # --------------------------------------------------------
    # 6.7 Kategorie odległości od centrum
    # --------------------------------------------------------

    if "centredistance" in df.columns:

        df["centre_dist_cat"] = pd.cut(

            df["centredistance"],

            bins=[
                0,
                2,
                5,
                10,
                20,
                np.inf
            ],

            labels=[
                "0-2 km",
                "2-5 km",
                "5-10 km",
                "10-20 km",
                ">20 km"
            ],

            include_lowest=True
        )

    # --------------------------------------------------------
    # 6.8 Liczba udogodnień
    # --------------------------------------------------------

    if has_cols:

        df["features_count"] = (

            df[has_cols]
            .fillna(False)
            .astype(bool)
            .sum(axis=1)

        )

    return df


print_section("ETAP 3: TWORZENIE ZMIENNYCH POCHODNYCH")

df_clean = create_derived_variables(
    df_clean,
    has_cols
)


# ============================================================
# 7. PRZYGOTOWANIE DANYCH NAJMU
# ============================================================

if not df_rent.empty:

    df_rent = normalize_columns(df_rent)

    if {
        "price",
        "squaremeters"
    }.issubset(df_rent.columns):

        df_rent["price"] = convert_numeric(
            df_rent["price"]
        )

        df_rent["squaremeters"] = convert_numeric(
            df_rent["squaremeters"]
        )

        df_rent["rent_per_sqm"] = np.where(

            (df_rent["price"] > 0) &
            (df_rent["squaremeters"] > 0),

            df_rent["price"] / df_rent["squaremeters"],

            np.nan
        )

        df_rent["log_rent"] = np.where(

            df_rent["price"] > 0,

            np.log(df_rent["price"]),

            np.nan
        )

    print(
        "Przygotowano dane najmu."
    )


# ============================================================
# 8. ANALIZA WARTOŚCI NIETYPOWYCH
# ============================================================

def analyze_outliers(df):

    print_section("ETAP 4: ANALIZA WARTOŚCI NIETYPOWYCH")

    report = {}

    logical_rules = {

        "price <= 0": (
            df["price"] <= 0
        ),

        "price > 50 mln": (
            df["price"] > 50_000_000
        ),

        "squaremeters < 10": (
            df["squaremeters"] < 10
        ),

        "squaremeters > 500": (
            df["squaremeters"] > 500
        )
    }

    optional_rules = {

        "rooms < 1": (
            "rooms",
            lambda x: x < 1
        ),

        "rooms > 20": (
            "rooms",
            lambda x: x > 20
        ),

        "buildyear < 1800": (
            "buildyear",
            lambda x: x < 1800
        ),

        "buildyear > current year": (
            "buildyear",
            lambda x: x > pd.Timestamp.now().year
        ),

        "floor < 0": (
            "floor",
            lambda x: x < 0
        )
    }

    for name, mask in logical_rules.items():

        mask = mask.fillna(False)

        report[name] = int(mask.sum())

        print(
            f"{name}: {mask.sum():,}"
        )

    for name, (column, condition) in optional_rules.items():

        if column in df.columns:

            mask = condition(
                df[column]
            ).fillna(False)

            report[name] = int(mask.sum())

            print(
                f"{name}: {mask.sum():,}"
            )

    # Kontrola piętra

    if {
        "floor",
        "floorcount"
    }.issubset(df.columns):

        mask = (
            df["floor"] > df["floorcount"]
        ).fillna(False)

        report["floor > floorcount"] = int(mask.sum())

        print(
            f"floor > floorcount: {mask.sum():,}"
        )

    # Metoda IQR dla ceny za m2

    values = df["price_per_sqm"].dropna()

    if len(values) > 0:

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (

            (df["price_per_sqm"] < lower) |
            (df["price_per_sqm"] > upper)

        ).fillna(False)

        report["price_per_sqm_IQR"] = int(mask.sum())

        print(
            f"Cena za m2 poza IQR: {mask.sum():,}"
        )

        print(
            f"Granice IQR: {lower:.2f} - {upper:.2f} PLN/m2"
        )

    return report


outlier_report = analyze_outliers(
    df_clean
)


# ============================================================
# 9. ANALIZA BRAKÓW DANYCH
# ============================================================

def analyze_missing(df):

    print_section("ETAP 5: ANALIZA BRAKÓW DANYCH")

    missing = df.isnull().sum()

    missing_pct = (
        missing / len(df) * 100
    ).round(2)

    missing_report = pd.DataFrame({

        "braki": missing,

        "procent": missing_pct

    })

    missing_report = (

        missing_report[
            missing_report["braki"] > 0
        ]

        .sort_values(
            "procent",
            ascending=False
        )

    )

    if missing_report.empty:

        print("Nie znaleziono braków danych.")

    else:

        print(
            missing_report.to_string()
        )

        # Wykres braków danych

        fig, ax = plt.subplots(

            figsize=(
                12,
                max(4, len(missing_report) * 0.4)
            )

        )

        missing_report["procent"].plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("% braków")
        ax.set_title("Braki danych według kolumn")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                "missing_values.png"
            ),
            dpi=120
        )

        plt.close()

        # Korelacja występowania braków

        if len(missing_report) > 1:

            cols = missing_report.index.tolist()

            missing_corr = (

                df[cols]
                .isnull()
                .astype(int)
                .corr()

            )

            fig, ax = plt.subplots(
                figsize=(10, 8)
            )

            sns.heatmap(

                missing_corr,

                annot=True,

                fmt=".2f",

                cmap="coolwarm",

                ax=ax

            )

            ax.set_title(
                "Współwystępowanie braków danych"
            )

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    OUTPUT_DIR,
                    "missing_patterns.png"
                ),
                dpi=120
            )

            plt.close()

    return missing_report


missing_df = analyze_missing(
    df_clean
)



# ============================================================
# DODATKOWA ANALIZA WZORCÓW BRAKÓW DANYCH
# ============================================================

def analyze_missing_patterns(df):

    print_section("DODATKOWA ANALIZA WZORCÓW BRAKÓW")

    df = df.copy()

    # --------------------------------------------------------
    # 1. Braki według miasta
    # --------------------------------------------------------

    missing_columns = [
        col for col in df.columns
        if df[col].isnull().any()
    ]

    city_missing = df.groupby("city", observed=False)[
        missing_columns
    ].apply(lambda x: x.isnull().mean() * 100)

    print("\nProcent braków według miasta:")
    print(city_missing.round(2).to_string())

    city_missing.to_csv(
        os.path.join(OUTPUT_DIR, "missing_by_city.csv")
    )

    # --------------------------------------------------------
    # 2. Braki według miesiąca
    # --------------------------------------------------------

    if "snapshot_month" in df.columns:

        df["snapshot_period"] = (
            df["snapshot_month"].dt.to_period("M").astype(str)
        )

        month_missing = df.groupby("snapshot_period")[
            missing_columns
        ].apply(lambda x: x.isnull().mean() * 100)

        print("\nProcent braków według miesiąca:")
        print(month_missing.round(2).to_string())

        month_missing.to_csv(
            os.path.join(OUTPUT_DIR, "missing_by_month.csv")
        )

    # --------------------------------------------------------
    # 3. Współwystępowanie braków
    # --------------------------------------------------------

    missing_indicators = df[missing_columns].isnull().astype(int)

    missing_corr = missing_indicators.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.heatmap(
        missing_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    ax.set_title("Korelacja występowania braków danych")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "missing_patterns_detailed.png"),
        dpi=150
    )

    plt.close()

    # --------------------------------------------------------
    # 4. Podsumowanie liczby braków w rekordach
    # --------------------------------------------------------

    df["missing_count"] = df[missing_columns].isnull().sum(axis=1)

    print("\nLiczba brakujących wartości w jednym rekordzie:")
    print(df["missing_count"].value_counts().sort_index())

    print(
        "\nOdsetek rekordów bez żadnych braków:",
        round((df["missing_count"] == 0).mean() * 100, 2),
        "%"
    )

    df["missing_count"].value_counts().sort_index().to_csv(
        os.path.join(OUTPUT_DIR, "missing_per_record.csv")
    )

    return city_missing, missing_corr


city_missing, missing_corr = analyze_missing_patterns(df_clean)


# ============================================================
# 10. OPCJONALNA IMPUTACJA BRAKÓW
# ============================================================


# ============================================================
# IMPUTACJA BRAKUJĄCYCH WARTOŚCI
# ============================================================

def impute_missing(df):

    print_section("ETAP 6: IMPUTACJA BRAKÓW DANYCH")

    df = df.copy()

    # Zachowanie oryginalnej liczby braków
    before = df.isnull().sum().sum()

    # --------------------------------------------------------
    # 1. Imputacja zmiennych numerycznych
    # --------------------------------------------------------

    numeric_columns = [
        "floor",
        "floorcount",
        "buildyear"
    ]

    for col in numeric_columns:

        if col not in df.columns:
            continue

        # Mediana dla danego miasta
        city_medians = df.groupby(
            "city",
            observed=False
        )[col].transform("median")

        # Mediana dla całego zbioru jako fallback
        global_median = df[col].median()

        # Najpierw mediana miasta, następnie globalna
        df[col] = df[col].fillna(city_medians)

        if pd.notna(global_median):
            df[col] = df[col].fillna(global_median)

    # --------------------------------------------------------
    # 2. Ponowne obliczenie zmiennych pochodnych
    # --------------------------------------------------------

    if {"buildyear", "year"}.issubset(df.columns):

        df["building_age"] = (
            df["year"] - df["buildyear"]
        )

    if {"floor", "floorcount"}.issubset(df.columns):

        df["floor_ratio"] = np.where(
            df["floorcount"] > 0,
            df["floor"] / df["floorcount"],
            np.nan
        )

    # --------------------------------------------------------
    # 3. Imputacja zmiennych kategorycznych
    # --------------------------------------------------------

    categorical_columns = [
        "condition",
        "buildingmaterial",
        "type",
        "ownership"
    ]

    for col in categorical_columns:

        if col not in df.columns:
            continue

        if isinstance(df[col].dtype, pd.CategoricalDtype):

            if "Nie podano" not in df[col].cat.categories:
                df[col] = df[col].cat.add_categories(
                    ["Nie podano"]
                )

        df[col] = df[col].fillna("Nie podano")

    # --------------------------------------------------------
    # 4. Podsumowanie
    # --------------------------------------------------------

    after = df.isnull().sum().sum()

    print(f"Braki przed imputacją: {before:,}")
    print(f"Braki po imputacji: {after:,}")
    print(f"Uzupełniono wartości: {before - after:,}")

    print("\nPozostałe braki:")

    remaining = df.isnull().sum()
    remaining = remaining[remaining > 0]

    print(remaining.to_string())

    return df


# Zachowanie wersji bez imputacji
df_clean_original = df_clean.copy()

# Wykonanie imputacji
df_clean = impute_missing(df_clean)


# ============================================================
# 11. EDA - STATYSTYKI OPISOWE I ROZKŁADY
# ============================================================

def eda_distributions(df):

    print_section("ETAP 7: EDA - ROZKŁADY ZMIENNYCH")

    columns = [

        "price",
        "price_per_sqm",
        "squaremeters",
        "rooms",
        "buildyear",
        "centredistance",
        "poicount"

    ]

    columns = [
        col for col in columns
        if col in df.columns
    ]

    stats = df[columns].describe().T

    stats["skew"] = df[columns].skew()

    stats["kurtosis"] = df[columns].kurt()

    print(
        stats.round(2).to_string()
    )

    plot_columns = columns[:6]

    if plot_columns:

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(18, 10)
        )

        axes = axes.flatten()

        for i, col in enumerate(plot_columns):

            df[col].dropna().plot(

                kind="hist",

                bins=50,

                ax=axes[i],

                edgecolor="white"

            )

            axes[i].set_title(
                f"Rozkład: {col}"
            )

            axes[i].set_xlabel(col)

        for i in range(len(plot_columns), len(axes)):

            axes[i].set_visible(False)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                "eda_distributions.png"
            ),
            dpi=120
        )

        plt.close()

    return stats


stats = eda_distributions(
    df_clean
)


# ============================================================
# 12. EDA - KORELACJE
# ============================================================

def eda_correlations(df):

    print_section("ETAP 8: EDA - KORELACJE")

    columns = [

        "price",
        "price_per_sqm",
        "squaremeters",
        "rooms",
        "floor",
        "floorcount",
        "buildyear",
        "building_age",
        "centredistance",
        "poicount",
        "features_count"

    ]

    columns = [
        col for col in columns
        if col in df.columns
    ]

    corr = df[columns].corr(
        method="pearson"
    )

    print(
        corr.round(2).to_string()
    )

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    sns.heatmap(

        corr,

        annot=True,

        fmt=".2f",

        cmap="coolwarm",

        center=0,

        ax=ax

    )

    ax.set_title(
        "Macierz korelacji - zmienne numeryczne"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "eda_correlations.png"
        ),
        dpi=120
    )

    plt.close()

    return corr


corr_matrix = eda_correlations(
    df_clean
)


# ============================================================
# 13. EDA - CENY WEDŁUG MIAST
# ============================================================

def eda_by_city(df):

    print_section("ETAP 9: EDA - CENY WEDŁUG MIAST")

    city_stats = (

        df.groupby(
            "city",
            observed=True
        )["price_per_sqm"]

        .agg([
            "count",
            "mean",
            "median",
            "std"
        ])

        .round(2)

        .sort_values(
            "median",
            ascending=False
        )

    )

    print(
        city_stats.to_string()
    )

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    order = city_stats.index.tolist()

    sns.boxplot(

        data=df,

        x="city",

        y="price_per_sqm",

        order=order,

        ax=ax

    )

    ax.set_title(
        "Cena za m2 według miasta"
    )

    ax.set_xlabel("Miasto")

    ax.set_ylabel("PLN/m2")

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "eda_price_by_city.png"
        ),
        dpi=120
    )

    plt.close()

    return city_stats


city_stats = eda_by_city(
    df_clean
)


# ============================================================
# 14. WCZYTANIE DANYCH NBP
# ============================================================

def load_nbp_data(file_path):

    print_section("ETAP 10: WCZYTANIE DANYCH NBP")

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Nie znaleziono pliku NBP: {file_path}"
        )

    df = pd.read_csv(

        file_path,

        sep=None,

        engine="python",

        encoding="utf-8-sig"

    )

    print(
        "Kolumny oryginalne:"
    )

    print(
        df.columns.tolist()
    )

    df = normalize_columns(df)

    print(
        "\nKolumny po standaryzacji:"
    )

    print(
        df.columns.tolist()
    )

    required = [

        "rynek",
        "miejsce",
        "rok",
        "kwartal_nr",
        "miesiace_notowan",
        "cena_ofertowa_zl_m2",
        "cena_transakcyjna_zl_m2"

    ]

    missing = [

        col for col in required

        if col not in df.columns

    ]

    if missing:

        raise ValueError(
            f"Brak wymaganych kolumn NBP: {missing}"
        )

    return df


df_nbp_raw = load_nbp_data(
    NBP_FILE
)


# ============================================================
# 14A. WCZYTANIE I PRZYGOTOWANIE DANYCH GUS
# ============================================================

def load_gus_file(file_path, variable_name):

    print_section(f"WCZYTANIE GUS: {variable_name}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Nie znaleziono pliku GUS: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=";",
        encoding="utf-8-sig",
        decimal=","
    )

    print("Oryginalne kolumny:")
    print(df.columns.tolist())

    # Kontrola wymaganych kolumn
    required = ["Kod", "Nazwa"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Brak kolumn w pliku GUS: {missing}"
        )

    # Wyszukanie kolumn zawierających lata
    year_columns = [
        col for col in df.columns
        if re.search(r";\d{4};", str(col))
    ]

    if not year_columns:
        raise ValueError(
            f"Nie znaleziono kolumn z latami w pliku: {file_path}"
        )

    # Zachowanie nazwy jednostki i wartości
    df = df[["Kod", "Nazwa"] + year_columns].copy()

    # Przekształcenie formatu szerokiego na długi
    df_long = df.melt(
        id_vars=["Kod", "Nazwa"],
        value_vars=year_columns,
        var_name="source_column",
        value_name=variable_name
    )

    # Wyodrębnienie roku z nazwy kolumny
    df_long["year"] = (
        df_long["source_column"]
        .str.extract(r";(\d{4});")
        .astype(int)
    )

    # Standaryzacja nazwy jednostki terytorialnej
    df_long["unit_name"] = df_long["Nazwa"].astype(str)

    df_long["unit_name_normalized"] = (
        df_long["unit_name"]
        .apply(normalize_text)
    )

    # Usunięcie prefiksu "Powiat m." lub "Powiat m. st."
    df_long["city"] = (
        df_long["unit_name_normalized"]
        .str.replace(
            r"^powiat\s+m\.\s*(?:st\.\s*)?",
            "",
            regex=True
        )
        .str.strip()
    )

    # Konwersja wartości na liczby
    df_long[variable_name] = convert_numeric(
        df_long[variable_name]
    )

    # Zachowanie tylko wybranych miast
    df_long = df_long[
        df_long["city"].isin(TARGET_CITIES)
    ].copy()

    # Kontrola duplikatów
    duplicates = df_long.duplicated(
        subset=["city", "year"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"Plik {file_path} zawiera "
            f"{duplicates} duplikatów city + year."
        )

    result = df_long[
        [
            "Kod",
            "unit_name",
            "city",
            "year",
            variable_name
        ]
    ].copy()

    print("\nLiczba rekordów:", len(result))
    print("Liczba miast:", result["city"].nunique())
    print("Lata:", sorted(result["year"].unique()))

    print("\nPodgląd danych:")
    print(result.head(10).to_string(index=False))

    return result


# ------------------------------------------------------------
# Wczytanie trzech zbiorów GUS
# ------------------------------------------------------------

gus_salary = load_gus_file(
    GUS_FILES["avg_salary"],
    "avg_salary"
)

gus_unemployment = load_gus_file(
    GUS_FILES["unemployment_rate"],
    "unemployment_rate"
)

gus_population = load_gus_file(
    GUS_FILES["population"],
    "population"
)


# ------------------------------------------------------------
# Połączenie trzech zbiorów GUS
# ------------------------------------------------------------

df_gus = gus_salary[
    ["Kod", "unit_name", "city", "year", "avg_salary"]
].merge(
    gus_unemployment[
        ["city", "year", "unemployment_rate"]
    ],
    on=["city", "year"],
    how="outer",
    validate="one_to_one"
).merge(
    gus_population[
        ["city", "year", "population"]
    ],
    on=["city", "year"],
    how="outer",
    validate="one_to_one"
)

# Kontrola danych
df_gus["year"] = df_gus["year"].astype(int)

print_section("PODSUMOWANIE DANYCH GUS")

print("Wymiary:", df_gus.shape)
print("Liczba miast:", df_gus["city"].nunique())

print("\nLiczba obserwacji według miasta:")
print(df_gus.groupby("city").size())

print("\nBraki danych:")
print(df_gus.isnull().sum())

print("\nPodgląd:")
print(df_gus.head(15).to_string(index=False))



# ============================================================
# 15. PRZYGOTOWANIE DANYCH NBP
# ============================================================

def prepare_nbp_data(df):

    print_section("ETAP 11: CZYSZCZENIE I PRZYGOTOWANIE NBP")

    df = normalize_columns(df)

    # --------------------------------------------------------
    # 15.1 Standaryzacja nazw miast
    # --------------------------------------------------------

    df["city"] = (
        df["miejsce"]
        .apply(normalize_text)
    )

    # --------------------------------------------------------
    # 15.2 Standaryzacja rynku
    # --------------------------------------------------------

    df["market"] = (
        df["rynek"]
        .apply(normalize_text)
    )

    # --------------------------------------------------------
    # 15.3 Konwersja roku i numeru kwartału
    # --------------------------------------------------------

    df["year"] = convert_numeric(
        df["rok"]
    )

    df["quarter_nr"] = convert_numeric(
        df["kwartal_nr"]
    )

    # --------------------------------------------------------
    # 15.4 Konwersja cen
    # --------------------------------------------------------

    df["nbp_offer_price"] = convert_numeric(
        df["cena_ofertowa_zl_m2"]
    )

    df["nbp_transaction_price"] = convert_numeric(
        df["cena_transakcyjna_zl_m2"]
    )

    # --------------------------------------------------------
    # 15.5 Czyszczenie rynku
    # --------------------------------------------------------

    df["market"] = df["market"].replace({

        "rynek wtorny": "wtorny",

        "rynek pierwotny": "pierwotny",

        "wtorny": "wtorny",

        "pierwotny": "pierwotny"

    })

    # --------------------------------------------------------
    # 15.6 Kontrola kwartałów
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "city",
            "year",
            "quarter_nr"
        ]
    ).copy()

    df["year"] = df["year"].astype(int)

    df["quarter_nr"] = df["quarter_nr"].astype(int)

    df = df[
        df["quarter_nr"].between(1, 4)
    ].copy()

    # --------------------------------------------------------
    # 15.7 Kontrola miast
    # --------------------------------------------------------

    df = df[
        df["city"].isin(TARGET_CITIES)
    ].copy()

    # --------------------------------------------------------
    # 15.8 Utworzenie klucza kwartału NBP
    # --------------------------------------------------------

    df["quarter"] = (

        df["year"].astype(str)

        + "Q"

        + df["quarter_nr"].astype(str)

    )

    # --------------------------------------------------------
    # 15.9 Kontrola okresów notowań
    # --------------------------------------------------------

    print(
        "\nPrzykładowe okresy notowań NBP:"
    )

    print(

        df[
            [
                "city",
                "year",
                "quarter_nr",
                "miesiace_notowan"
            ]
        ]

        .drop_duplicates()

        .head(12)

        .to_string(index=False)

    )

    # --------------------------------------------------------
    # 15.10 Kontrola typów rynku
    # --------------------------------------------------------

    print(
        "\nRodzaje rynku w danych NBP:"
    )

    print(
        df["market"].value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # 15.11 Agregacja danych NBP
    # --------------------------------------------------------

    # W razie wystąpienia kilku rekordów dla tego samego
    # miasta, kwartału i rynku obliczana jest średnia.

    grouped = (

        df.groupby(
            [
                "city",
                "quarter",
                "market"
            ],
            as_index=False
        )

        .agg({

            "nbp_offer_price": "mean",

            "nbp_transaction_price": "mean"

        })

    )

    # --------------------------------------------------------
    # 15.12 Pivot rynku
    # --------------------------------------------------------

    nbp_wide = grouped.pivot(

        index=[
            "city",
            "quarter"
        ],

        columns="market",

        values=[
            "nbp_offer_price",
            "nbp_transaction_price"
        ]

    )

    nbp_wide.columns = [

        f"{value}_{market}"

        for value, market in nbp_wide.columns

    ]

    nbp_wide = nbp_wide.reset_index()

    nbp_wide.columns.name = None

    print(
        "\nWymiary danych NBP po przygotowaniu:"
    )

    print(
        nbp_wide.shape
    )

    print(
        "\nKolumny przygotowanego NBP:"
    )

    print(
        nbp_wide.columns.tolist()
    )

    return nbp_wide


df_nbp = prepare_nbp_data(
    df_nbp_raw
)


# ============================================================
# 16. PRZYPISANIE MIESIĘCY KAGGLE DO KWARTAŁÓW NBP
# ============================================================

def create_nbp_quarter(df):

    """
    Kwartały NBP według okresów notowań:

    I kw.   grudzień - luty
    II kw.  marzec - maj
    III kw. czerwiec - sierpień
    IV kw.  wrzesień - listopad

    Grudzień należy do I kwartału następnego roku.

    Przykład:
    grudzień 2006 -> 2007Q1
    styczeń 2007  -> 2007Q1
    luty 2007     -> 2007Q1
    """

    df = df.copy()

    dates = pd.to_datetime(
        df["snapshot_month"],
        errors="coerce"
    )

    year = dates.dt.year
    month = dates.dt.month

    quarter_nr = np.select(

        [
            month.isin([12, 1, 2]),

            month.isin([3, 4, 5]),

            month.isin([6, 7, 8]),

            month.isin([9, 10, 11])

        ],

        [
            1,
            2,
            3,
            4
        ],

        default=np.nan

    )

    nbp_year = np.where(
        month == 12,
        year + 1,
        year
    )

    df["nbp_year"] = nbp_year

    df["nbp_quarter_nr"] = quarter_nr

    df["quarter"] = (

        pd.Series(
            df["nbp_year"],
            index=df.index
        ).astype("Int64").astype(str)

        + "Q"

        + pd.Series(
            df["nbp_quarter_nr"],
            index=df.index
        ).astype("Int64").astype(str)

    )

    df.loc[
        dates.isna(),
        "quarter"
    ] = pd.NA

    return df


# ============================================================
# 17. DIAGNOSTYKA ZGODNOŚCI DANYCH
# ============================================================

def diagnose_merge(df_apartments, df_nbp):

    print_section("ETAP 12: DIAGNOSTYKA ŁĄCZENIA")

    df_test = create_nbp_quarter(
        df_apartments
    )

    kaggle_cities = set(
        df_test["city"].dropna().unique()
    )

    nbp_cities = set(
        df_nbp["city"].dropna().unique()
    )

    kaggle_quarters = set(
        df_test["quarter"].dropna().unique()
    )

    nbp_quarters = set(
        df_nbp["quarter"].dropna().unique()
    )

    print(
        "\nMiasta Kaggle:"
    )

    print(
        sorted(kaggle_cities)
    )

    print(
        "\nMiasta NBP:"
    )

    print(
        sorted(nbp_cities)
    )

    print(
        "\nWspólne miasta:"
    )

    print(
        sorted(kaggle_cities & nbp_cities)
    )

    print(
        "\nLiczba wspólnych miast:"
    )

    print(
        len(kaggle_cities & nbp_cities)
    )

    print(
        "\nLiczba kwartałów Kaggle:"
    )

    print(
        len(kaggle_quarters)
    )

    print(
        "\nLiczba kwartałów NBP:"
    )

    print(
        len(nbp_quarters)
    )

    print(
        "\nWspólne kwartały:"
    )

    print(
        sorted(kaggle_quarters & nbp_quarters)
    )

    print(
        "\nPrzykładowe klucze Kaggle:"
    )

    print(

        df_test[
            [
                "city",
                "snapshot_month",
                "quarter"
            ]
        ]

        .drop_duplicates()

        .head(15)

        .to_string(index=False)

    )

    print(
        "\nPrzykładowe klucze NBP:"
    )

    print(

        df_nbp[
            [
                "city",
                "quarter"
            ]
        ]

        .drop_duplicates()

        .head(15)

        .to_string(index=False)

    )


diagnose_merge(
    df_clean,
    df_nbp
)


# ============================================================
# 18. ŁĄCZENIE KAGGLE + NBP
# ============================================================

def merge_with_nbp(df_apartments, df_nbp):

    print_section("ETAP 13: ŁĄCZENIE KAGGLE + NBP")

    df = create_nbp_quarter(
        df_apartments
    )

    # Kontrola unikalności kluczy NBP

    duplicate_keys = df_nbp.duplicated(
        subset=[
            "city",
            "quarter"
        ]
    ).sum()

    if duplicate_keys > 0:

        raise ValueError(
            f"NBP zawiera {duplicate_keys} "
            "zduplikowanych kluczy city + quarter."
        )

    # Połączenie lewostronne.
    # Zachowujemy wszystkie oferty Kaggle.

    df_merged = df.merge(

        df_nbp,

        on=[
            "city",
            "quarter"
        ],

        how="left",

        indicator=True,

        validate="many_to_one"

    )

    print(
        f"Liczba ofert przed połączeniem: {len(df):,}"
    )

    print(
        f"Liczba ofert po połączeniu: {len(df_merged):,}"
    )

    print(
        "\nStatus połączenia:"
    )

    print(
        df_merged["_merge"].value_counts()
    )

    df_merged["nbp_matched"] = (
        df_merged["_merge"] == "both"
    )

    matched = df_merged["nbp_matched"].sum()

    total = len(df_merged)

    match_pct = (
        matched / total * 100
        if total > 0
        else 0
    )

    print(
        f"\nDopasowane rekordy: {matched:,} "
        f"({match_pct:.2f}%)"
    )

    print(
        f"Niedopasowane rekordy: {total - matched:,}"
    )

    if matched == 0:

        print(
            "\nUWAGA: Nie dopasowano żadnego rekordu NBP. "
            "Sprawdź zakres dat i nazwy miast."
        )

    df_merged = df_merged.drop(
        columns=["_merge"]
    )

    return df_merged


df_final = merge_with_nbp(
    df_clean,
    df_nbp
)


# ============================================================
# 18A. ŁĄCZENIE KAGGLE + NBP + GUS
# ============================================================

def merge_with_gus(df_apartments, df_gus):

    print_section("ETAP 13A: ŁĄCZENIE Z DANYMI GUS")

    df = df_apartments.copy()

    df["year"] = df["year"].astype(int)
    df_gus["year"] = df_gus["year"].astype(int)

    # Kontrola unikalności kluczy GUS
    duplicates = df_gus.duplicated(
        subset=["city", "year"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"GUS zawiera {duplicates} "
            "zduplikowanych kluczy city + year."
        )

    # Połączenie po mieście i roku
    df_merged = df.merge(
        df_gus[
            [
                "city",
                "year",
                "avg_salary",
                "unemployment_rate",
                "population"
            ]
        ],
        on=["city", "year"],
        how="left",
        indicator=True,
        validate="many_to_one"
    )

    df_merged["gus_matched"] = (
        df_merged["_merge"] == "both"
    )

    matched = df_merged["gus_matched"].sum()
    total = len(df_merged)

    match_pct = (
        matched / total * 100
        if total > 0
        else 0
    )

    print("\nStatus połączenia GUS:")
    print(df_merged["_merge"].value_counts())

    print(
        f"\nDopasowane oferty: {matched:,} "
        f"({match_pct:.2f}%)"
    )

    print(
        f"Niedopasowane oferty: {total - matched:,}"
    )

    print("\nBraki w zmiennych GUS:")

    gus_columns = [
        "avg_salary",
        "unemployment_rate",
        "population"
    ]

    print(
        df_merged[gus_columns].isnull().sum()
    )

    df_merged = df_merged.drop(
        columns=["_merge"]
    )

    return df_merged


df_final = merge_with_gus(
    df_final,
    df_gus
)



# ============================================================
# 19. ANALIZA WYNIKÓW ŁĄCZENIA
# ============================================================

def analyze_merge_results(df):

    print_section("ETAP 14: ANALIZA WYNIKÓW ŁĄCZENIA")

    nbp_columns = [

        col for col in df.columns

        if col.startswith("nbp_")

        and col != "nbp_matched"

    ]

    if not nbp_columns:

        print(
            "Nie znaleziono kolumn NBP."
        )

        return

    print(
        "\nBraki w zmiennych NBP:"
    )

    print(
        df[nbp_columns].isnull().sum()
    )

    print(
        "\nDopasowanie według miasta:"
    )

    city_match = (

        df.groupby("city")

        .agg(

            offers=("city", "size"),

            matched=("nbp_matched", "sum")

        )

    )

    city_match["match_pct"] = (

        city_match["matched"] /
        city_match["offers"] * 100

    ).round(2)

    print(
        city_match.to_string()
    )

    city_match.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "nbp_match_by_city.csv"
        )
    )


analyze_merge_results(
    df_final
)


# ============================================================
# 20. WYBÓR ZMIENNYCH DO ANALIZY
# ============================================================

def select_analysis_subset(df):

    print_section("ETAP 15: WYBÓR ZMIENNYCH")

    model_columns = [

        "city",

        "price",

        "price_per_sqm",

        "squaremeters",

        "rooms",

        "floor",

        "floorcount",

        "buildyear",

        "building_age",

        "centredistance",

        "poicount",

        "type",

        "condition",

        "ownership",

        "features_count",

        "snapshot_month",

        "year",

        "month",

        "quarter",

        "nbp_matched",

        "avg_salary",

        "unemployment_rate",

        "population",

        "gus_matched"

    ]

    # Dodanie zmiennych NBP

    nbp_columns = [

        col for col in df.columns

        if col.startswith("nbp_")

    ]

    model_columns += nbp_columns

    # Usunięcie powtórzeń i nieistniejących kolumn

    model_columns = list(
        dict.fromkeys(

            col for col in model_columns

            if col in df.columns

        )
    )

    df_subset = df[
        model_columns
    ].copy()

    print(
        f"Wybrano {len(model_columns)} zmiennych:"
    )

    print(
        model_columns
    )

    print(
        f"Liczba rekordów: {len(df_subset):,}"
    )

    return df_subset


df_model = select_analysis_subset(
    df_final
)


# ============================================================
# 21. ZAPIS WYNIKÓW
# ============================================================

print_section("ETAP 16: ZAPIS WYNIKÓW")

# 1. Oczyszczone dane Kaggle

df_clean.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "apartments_clean.csv"
    ),

    index=False

)

# 2. Przygotowane dane NBP

df_nbp.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "nbp_clean.csv"
    ),

    index=False

)


# 2A. Przygotowane dane GUS

df_gus.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "gus_clean.csv"
    ),
    index=False
)

# 2B. Raport braków danych GUS

gus_missing_report = pd.DataFrame({
    "braki": df_gus.isnull().sum(),
    "procent": (
        df_gus.isnull().mean() * 100
    ).round(2)
})

gus_missing_report.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "gus_missing_report.csv"
    )
)

# 2C. Raport dopasowania GUS według miasta

gus_match_by_city = (
    df_final.groupby("city")
    .agg(
        offers=("city", "size"),
        matched=("gus_matched", "sum")
    )
)

gus_match_by_city["match_pct"] = (
    gus_match_by_city["matched"]
    / gus_match_by_city["offers"] * 100
).round(2)

gus_match_by_city.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "gus_match_by_city.csv"
    )
)

# 3. Połączone dane Kaggle + NBP

df_final.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "apartments_merged.csv"
    ),

    index=False

)

# 4. Dane przygotowane do dalszej analizy

df_model.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "apartments_model_ready.csv"
    ),

    index=False

)

# 5. Dane najmu

if not df_rent.empty:

    df_rent.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "rent_clean.csv"
        ),

        index=False

    )

# 6. Raport braków danych

missing_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "missing_report.csv"
    )

)

# 7. Raport wartości odstających

pd.DataFrame(
    [outlier_report]
).to_csv(

    os.path.join(
        OUTPUT_DIR,
        "outliers_report.csv"
    ),

    index=False

)


# ============================================================
# 22. PODSUMOWANIE
# ============================================================

print_section("PODSUMOWANIE PROJEKTU")

print(
    f"Liczba ofert Kaggle: {len(df_clean):,}"
)

print(
    f"Liczba rekordów NBP: {len(df_nbp):,}"
)

print(
    f"Liczba rekordów po połączeniu: {len(df_final):,}"
)

print(
    f"Liczba dopasowanych ofert: "
    f"{df_final['nbp_matched'].sum():,}"
)

print(
    f"Liczba miast: {df_final['city'].nunique()}"
)

print(
    f"Zakres danych Kaggle: "
    f"{df_clean['snapshot_month'].min()} - "
    f"{df_clean['snapshot_month'].max()}"
)

print(
    f"Zakres kwartałów NBP: "
    f"{df_nbp['quarter'].min()} - "
    f"{df_nbp['quarter'].max()}"
)

print(
    f"Liczba rekordów GUS: {len(df_gus):,}"
)

print(
    f"Liczba dopasowanych ofert GUS: "
    f"{df_final['gus_matched'].sum():,}"
)

print(
    "\nPliki zapisano w:"
)

print(
    os.path.abspath(OUTPUT_DIR)
)

print(
    "\nUtworzone pliki:"
)

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(
        " - " + filename
    )

print_section("KONIEC PRZYGOTOWANIA DANYCH")





print("\n=== KONTROLA DANYCH GUS ===")

print("\nLiczba rekordów według miasta:")
print(
    df_gus.groupby("city").size()
)

print("\nLiczba rekordów według roku:")
print(
    df_gus.groupby("year").size()
)

print("\nZakres lat GUS:")
print(
    df_gus["year"].min(),
    "-",
    df_gus["year"].max()
)

print("\nDostępność wskaźników:")
print(
    df_gus[
        [
            "avg_salary",
            "unemployment_rate",
            "population"
        ]
    ].notna().sum()
)

print("\nDane GUS:")
print(
    df_gus.sort_values(
        ["city", "year"]
    ).to_string(index=False)
)


print("\n=== PORÓWNANIE DOPASOWAŃ ===")

print(
    "NBP:",
    df_final["nbp_matched"].sum()
)

print(
    "GUS:",
    df_final["gus_matched"].sum()
)

print(
    "Oba źródła:",
    (
        df_final["nbp_matched"]
        & df_final["gus_matched"]
    ).sum()
)