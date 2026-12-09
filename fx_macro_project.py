"""
Foreign Exchange & Macroeconomic Data Analysis (2020–2025)
Sources:
  - NBP: daily exchange rates (Table A)
  - ECB Data API: main refinancing operations rate
  - Eurostat: HICP annual rate of change, all-items

Run:
    python fx_macro_project.py

Outputs are written to ./fx_macro_output/
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ----------------------------- CONFIGURATION -----------------------------

START_DATE = date(2020, 1, 1)
END_DATE = date(2025, 12, 31)

CURRENCIES = ["eur", "usd", "chf", "gbp"]
EUROSTAT_GEOS = ["PL", "EA20"]  # Poland and euro area (20 countries)
EUROSTAT_DATASET = "prc_hicp_manr"
EUROSTAT_COICOP = "CP00"        # All-items HICP
EUROSTAT_UNIT = "RCH_A"         # Annual rate of change, percent

# ECB: Main refinancing operations rate, daily observations, percent.
ECB_SERIES_KEY = "D.U2.EUR.4F.KR.MRR_FR.LEV"

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "fx_macro_output"
RAW_DIR = OUTPUT_DIR / "data" / "raw"
PROCESSED_DIR = OUTPUT_DIR / "data" / "processed"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"

for folder in [RAW_DIR, PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(OUTPUT_DIR / "project.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("fx_macro_project")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FX-Macro-Data-Analysis-Student-Project/1.0"})


# ----------------------------- HELPERS -----------------------------

def save_json(data: Any, path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_get(url: str, params: dict | None = None, timeout: int = 60) -> requests.Response:
    """GET with a small retry policy."""
    last_error = None
    for attempt in range(3):
        try:
            response = SESSION.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            log.warning("Request failed (attempt %s/3): %s", attempt + 1, exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not retrieve {url}: {last_error}")


def month_start(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.to_period("M").dt.to_timestamp()


# ----------------------------- 1. DATA COLLECTION -----------------------------

def fetch_nbp_currency(currency: str) -> pd.DataFrame:
    """
    NBP Table A endpoint allows at most 93 days per request.
    We use 90-day chunks to stay safely within the limit.
    """
    url = f"https://api.nbp.pl/api/exchangerates/rates/a/{currency}"
    frames = []
    chunk_start = START_DATE

    while chunk_start <= END_DATE:
        chunk_end = min(chunk_start + timedelta(days=89), END_DATE)
        # NBP dates are part of the URL path (not query parameters).
        chunk_url = f"{url}/{chunk_start.isoformat()}/{chunk_end.isoformat()}/"
        response = safe_get(chunk_url, params={"format": "json"})
        payload = response.json()

        # Keep the original API response for reproducibility/audit.
        raw_name = f"nbp_{currency}_{chunk_start}_{chunk_end}.json"
        save_json(payload, RAW_DIR / raw_name)

        rates = payload.get("rates", [])
        chunk = pd.DataFrame(rates)
        if not chunk.empty:
            chunk = chunk.rename(columns={"code": "currency"})
            chunk["currency"] = currency.upper()
            chunk["date"] = pd.to_datetime(chunk["effectiveDate"], errors="coerce")
            chunk["rate"] = pd.to_numeric(chunk["mid"], errors="coerce")
            frames.append(chunk[["date", "currency", "rate"]])

        chunk_start = chunk_end + timedelta(days=1)

    if not frames:
        raise ValueError(f"No NBP observations returned for {currency.upper()}.")

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values("date").reset_index(drop=True)
    return result


def fetch_all_nbp() -> pd.DataFrame:
    log.info("Downloading NBP daily exchange rates...")
    data = pd.concat(
        [fetch_nbp_currency(currency) for currency in CURRENCIES],
        ignore_index=True,
    )
    data.to_csv(RAW_DIR / "nbp_exchange_rates.csv", index=False)
    return data


def fetch_ecb_interest_rate() -> pd.DataFrame:
    log.info("Downloading ECB main refinancing rate...")
    url = f"https://data-api.ecb.europa.eu/service/data/FM/{ECB_SERIES_KEY}"
    params = {
        "startPeriod": START_DATE.isoformat(),
        "endPeriod": END_DATE.isoformat(),
        "format": "csvdata",
    }
    response = safe_get(url, params=params)
    (RAW_DIR / "ecb_interest_rate.csv").write_bytes(response.content)

    from io import StringIO
    frame = pd.read_csv(StringIO(response.text))

    required = {"TIME_PERIOD", "OBS_VALUE"}
    if not required.issubset(frame.columns):
        raise ValueError(
            "Unexpected ECB CSV structure. Expected columns TIME_PERIOD and OBS_VALUE; "
            f"received: {list(frame.columns)}"
        )

    result = frame[["TIME_PERIOD", "OBS_VALUE"]].copy()
    result.columns = ["date", "ecb_rate"]
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result["ecb_rate"] = pd.to_numeric(result["ecb_rate"], errors="coerce")
    result = result.dropna(subset=["date"]).sort_values("date")
    result.to_csv(RAW_DIR / "ecb_interest_rate_clean_format.csv", index=False)
    return result


def flatten_jsonstat(payload: dict) -> pd.DataFrame:
    """
    Convert a Eurostat JSON-stat 2.0 response into a tidy DataFrame.
    Handles dimensions in the order supplied by the API.
    """
    dimension_ids = payload["id"]
    sizes = payload["size"]
    dimensions = payload["dimension"]

    categories = []
    for dim_id in dimension_ids:
        category_index = dimensions[dim_id]["category"]["index"]
        if isinstance(category_index, dict):
            ordered = [key for key, _ in sorted(category_index.items(), key=lambda x: x[1])]
        else:
            ordered = list(category_index)
        categories.append(ordered)

    values = payload.get("value", {})
    rows = []

    for positions in itertools.product(*[range(size) for size in sizes]):
        flat_index = 0
        for dimension_position, position in enumerate(positions):
            flat_index = flat_index * sizes[dimension_position] + position
        value = values.get(str(flat_index)) if isinstance(values, dict) else (
            values[flat_index] if flat_index < len(values) else None
        )

        row = {
            dim_id: categories[i][positions[i]]
            for i, dim_id in enumerate(dimension_ids)
        }
        row["value"] = value
        rows.append(row)

    return pd.DataFrame(rows)


def fetch_eurostat_hicp() -> pd.DataFrame:
    log.info("Downloading Eurostat HICP data...")
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/"
        f"statistics/1.0/data/{EUROSTAT_DATASET}"
    )
    params = {
        "geo": EUROSTAT_GEOS,
        "coicop": EUROSTAT_COICOP,
        "unit": EUROSTAT_UNIT,
        "sinceTimePeriod": START_DATE.strftime("%Y-%m"),
        "untilTimePeriod": END_DATE.strftime("%Y-%m"),
        "lang": "en",
    }
    response = safe_get(url, params=params)
    payload = response.json()
    save_json(payload, RAW_DIR / "eurostat_hicp.json")

    frame = flatten_jsonstat(payload)

    needed = {"geo", "time", "value"}
    if not needed.issubset(frame.columns):
        raise ValueError(
            "Unexpected Eurostat response dimensions. "
            f"Expected {needed}; received {set(frame.columns)}"
        )

    frame = frame.rename(columns={"time": "month", "value": "hicp_yoy"})
    frame["month"] = pd.to_datetime(frame["month"] + "-01", errors="coerce")
    frame["hicp_yoy"] = pd.to_numeric(frame["hicp_yoy"], errors="coerce")
    frame = frame[["month", "geo", "hicp_yoy"]]
    frame = frame.dropna(subset=["month"]).sort_values(["geo", "month"])
    frame.to_csv(RAW_DIR / "eurostat_hicp.csv", index=False)
    return frame


# ----------------------------- 2. DATA QUALITY -----------------------------

def data_quality_report(name: str, df: pd.DataFrame) -> dict:
    report = {
        "dataset": name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_percent_all_cells": round(
            float(df.isna().sum().sum() / max(df.size, 1) * 100), 3
        ),
        "columns_detail": {},
    }

    for col in df.columns:
        report["columns_detail"][col] = {
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "missing_percent": round(float(df[col].isna().mean() * 100), 3),
            "unique_values": int(df[col].nunique(dropna=True)),
        }

    return report


def validate_and_clean_nbp(nbp: pd.DataFrame) -> pd.DataFrame:
    data = nbp.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["rate"] = pd.to_numeric(data["rate"], errors="coerce")
    data["currency"] = data["currency"].astype(str).str.upper().str.strip()

    data = data.dropna(subset=["date", "currency", "rate"])
    data = data.drop_duplicates(subset=["date", "currency"], keep="last")
    data = data[data["rate"] > 0]
    data = data[data["currency"].isin([c.upper() for c in CURRENCIES])]
    return data.sort_values(["date", "currency"]).reset_index(drop=True)


def validate_ecb(ecb: pd.DataFrame) -> pd.DataFrame:
    data = ecb.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["ecb_rate"] = pd.to_numeric(data["ecb_rate"], errors="coerce")
    data = data.dropna(subset=["date"])
    data = data.drop_duplicates(subset=["date"], keep="last")
    return data.sort_values("date").reset_index(drop=True)


def validate_hicp(hicp: pd.DataFrame) -> pd.DataFrame:
    data = hicp.copy()
    data["month"] = pd.to_datetime(data["month"], errors="coerce")
    data["hicp_yoy"] = pd.to_numeric(data["hicp_yoy"], errors="coerce")
    data["geo"] = data["geo"].astype(str).str.upper().str.strip()
    data = data.dropna(subset=["month"])
    data = data.drop_duplicates(subset=["month", "geo"], keep="last")
    return data.sort_values(["month", "geo"]).reset_index(drop=True)


# ----------------------------- 3. TRANSFORMATIONS & MERGING -----------------------------

def make_daily_dataset(nbp: pd.DataFrame, ecb: pd.DataFrame) -> pd.DataFrame:
    wide = nbp.pivot(index="date", columns="currency", values="rate").reset_index()
    wide.columns.name = None

    # ECB daily observations can have a different publication calendar.
    # Merge by exact date; no future values are carried backwards.
    daily = wide.merge(ecb, on="date", how="left", validate="one_to_one")
    daily = daily.sort_values("date").reset_index(drop=True)

    for currency in [c.upper() for c in CURRENCIES]:
        if currency not in daily.columns:
            continue
        daily[f"{currency.lower()}_daily_return_pct"] = (
            daily[currency].pct_change(fill_method=None) * 100
        )
        daily[f"{currency.lower()}_log_return_pct"] = (
            np.log(daily[currency] / daily[currency].shift(1)) * 100
        )
        daily[f"{currency.lower()}_volatility_20d"] = (
            daily[f"{currency.lower()}_log_return_pct"].rolling(20, min_periods=15).std()
        )
        daily[f"{currency.lower()}_volatility_60d"] = (
            daily[f"{currency.lower()}_log_return_pct"].rolling(60, min_periods=40).std()
        )

    daily.to_csv(PROCESSED_DIR / "daily_exchange_rates.csv", index=False)
    return daily


def make_monthly_dataset(
    nbp: pd.DataFrame, ecb: pd.DataFrame, hicp: pd.DataFrame
) -> pd.DataFrame:
    nbp_monthly = nbp.copy()
    nbp_monthly["month"] = nbp_monthly["date"].dt.to_period("M").dt.to_timestamp()

    monthly_fx = nbp_monthly.groupby(["month", "currency"])["rate"].agg(
        monthly_avg="mean",
        monthly_min="min",
        monthly_max="max",
        observations="count",
    ).reset_index()
    monthly_fx["monthly_range"] = monthly_fx["monthly_max"] - monthly_fx["monthly_min"]

    fx_wide = monthly_fx.pivot(
        index="month", columns="currency",
        values=["monthly_avg", "monthly_min", "monthly_max", "monthly_range", "observations"]
    )
    fx_wide.columns = [f"{metric}_{currency.lower()}" for metric, currency in fx_wide.columns]
    fx_wide = fx_wide.reset_index()

    ecb_monthly = ecb.copy()
    ecb_monthly["month"] = ecb_monthly["date"].dt.to_period("M").dt.to_timestamp()
    ecb_monthly = ecb_monthly.groupby("month", as_index=False)["ecb_rate"].mean()
    ecb_monthly = ecb_monthly.rename(columns={"ecb_rate": "ecb_rate_monthly_avg"})

    hicp_wide = hicp.pivot(index="month", columns="geo", values="hicp_yoy").reset_index()
    hicp_wide.columns.name = None
    rename = {}
    if "PL" in hicp_wide.columns:
        rename["PL"] = "inflation_pl_yoy_pct"
    if "EA20" in hicp_wide.columns:
        rename["EA20"] = "inflation_ea20_yoy_pct"
    hicp_wide = hicp_wide.rename(columns=rename)

    monthly = (
        fx_wide.merge(ecb_monthly, on="month", how="left")
        .merge(hicp_wide, on="month", how="left")
        .sort_values("month")
        .reset_index(drop=True)
    )

    if {"inflation_pl_yoy_pct", "inflation_ea20_yoy_pct"}.issubset(monthly.columns):
        monthly["inflation_diff_pl_minus_ea_pp"] = (
            monthly["inflation_pl_yoy_pct"] - monthly["inflation_ea20_yoy_pct"]
        )

    monthly.to_csv(PROCESSED_DIR / "monthly_merged_dataset.csv", index=False)
    monthly_fx.to_csv(PROCESSED_DIR / "monthly_fx_long.csv", index=False)
    return monthly


# ----------------------------- 4. MISSING VALUES & OUTLIERS -----------------------------


def missing_data_analysis(df: pd.DataFrame, name: str) -> pd.DataFrame:
    summary = pd.DataFrame({
        "column": df.columns,
        "missing_count": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [
            float(df[c].isna().mean() * 100) for c in df.columns
        ],
    }).sort_values("missing_percent", ascending=False)

    summary.to_csv(
        REPORTS_DIR / f"{name}_missing_values.csv",
        index=False
    )

    sample = df.copy()

    if len(sample) > 1500:
        sample = sample.sample(1500, random_state=42).sort_index()

    # 0 = available data, 1 = missing data
    missing_matrix = sample.isna().T.astype(int)

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(["#24476B", "#F2F2F2"])

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.imshow(
        missing_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=1
    )

    ax.set_yticks(range(len(sample.columns)))
    ax.set_yticklabels(sample.columns)

    ax.set_xlabel("Observations")
    ax.set_ylabel("Variables")
    ax.set_title(f"Missing Data Pattern – {name}")

    legend_elements = [
        Patch(facecolor="#24476B", label="Available data"),
        Patch(facecolor="#F2F2F2", edgecolor="gray", label="Missing data")
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{name}_missingness.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    return summary


def outlier_analysis(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Detect unusual daily log returns using IQR and Z-score.
    Outliers are flagged, not automatically deleted.
    """
    rows = []
    for currency in [c.upper() for c in CURRENCIES]:
        col = f"{currency.lower()}_log_return_pct"
        if col not in daily.columns:
            continue

        values = daily[col].dropna()
        if values.empty:
            continue

        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mean = values.mean()
        std = values.std(ddof=1)

        flags = daily[["date", col]].copy()
        flags["currency"] = currency
        flags["iqr_outlier"] = (flags[col] < lower) | (flags[col] > upper)
        if std and not math.isclose(std, 0):
            flags["z_score"] = (flags[col] - mean) / std
            flags["zscore_outlier"] = flags["z_score"].abs() > 3
        else:
            flags["z_score"] = np.nan
            flags["zscore_outlier"] = False

        flags = flags[flags["iqr_outlier"] | flags["zscore_outlier"]]
        rows.append(flags.rename(columns={col: "log_return_pct"}))

    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["date", "log_return_pct", "currency", "iqr_outlier", "z_score", "zscore_outlier"]
    )
    result.to_csv(REPORTS_DIR / "outlier_flags.csv", index=False)
    return result


def demonstrate_imputation(monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Demonstrates imputation on a copy of the monthly dataset.
    The original analysis dataset remains unchanged.
    Only short internal gaps are interpolated; leading/trailing gaps stay missing.
    """
    demo = monthly.copy()
    numeric_cols = demo.select_dtypes(include=np.number).columns.tolist()

    for col in numeric_cols:
        demo[f"{col}_interpolated_demo"] = demo[col].interpolate(
            method="linear", limit=2, limit_area="inside"
        )

    demo.to_csv(PROCESSED_DIR / "monthly_imputation_demonstration.csv", index=False)
    return demo


# ----------------------------- 5. EDA & VISUALIZATIONS -----------------------------

def create_eda_outputs(daily: pd.DataFrame, monthly: pd.DataFrame) -> None:
    currencies = [c.upper() for c in CURRENCIES]

    # Exchange-rate time series.
    plt.figure(figsize=(14, 7))
    for currency in currencies:
        if currency in daily.columns:
            plt.plot(daily["date"], daily[currency], label=f"{currency}/PLN", linewidth=1)
    plt.title("Daily exchange rates against PLN (NBP Table A)")
    plt.xlabel("Date")
    plt.ylabel("PLN per 1 unit of foreign currency")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_daily_exchange_rates.png", dpi=160)
    plt.close()

    # Histograms of daily log returns.
    return_cols = [f"{c.lower()}_log_return_pct" for c in currencies
                   if f"{c.lower()}_log_return_pct" in daily.columns]
    if return_cols:
        daily[return_cols].hist(bins=50, figsize=(13, 9))
        plt.suptitle("Distribution of daily log returns (%)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "02_log_return_histograms.png", dpi=160)
        plt.close()

    # Boxplots of returns.
    if return_cols:
        plt.figure(figsize=(11, 6))
        daily[return_cols].rename(
            columns={c: c.replace("_log_return_pct", "").upper() for c in return_cols}
        ).boxplot()
        plt.title("Daily log-return distributions")
        plt.ylabel("Log return (%)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "03_returns_boxplot.png", dpi=160)
        plt.close()

    # Rolling volatility for EUR and USD.
    plt.figure(figsize=(14, 6))
    for currency in ["eur", "usd", "chf", "gbp"]:
        col = f"{currency}_volatility_20d"
        if col in daily.columns:
            plt.plot(daily["date"], daily[col], label=f"{currency.upper()} 20-day volatility")
    plt.title("20-day rolling volatility of daily log returns")
    plt.xlabel("Date")
    plt.ylabel("Rolling standard deviation (%)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_rolling_volatility.png", dpi=160)
    plt.close()

    # Monthly inflation comparison, if Eurostat returned both series.
    inflation_cols = [
        c for c in ["inflation_pl_yoy_pct", "inflation_ea20_yoy_pct"]
        if c in monthly.columns
    ]
    if inflation_cols:
        plt.figure(figsize=(13, 6))
        for col in inflation_cols:
            plt.plot(monthly["month"], monthly[col], label=col)
        plt.title("HICP annual rate of change: Poland vs euro area")
        plt.xlabel("Month")
        plt.ylabel("Percent")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "05_inflation_comparison.png", dpi=160)
        plt.close()

    # Correlation heatmap (numeric columns only).
    numeric = monthly.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        corr = numeric.corr(method="pearson")
        corr.to_csv(REPORTS_DIR / "monthly_correlation_matrix.csv")
        fig, ax = plt.subplots(figsize=(12, 10))
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
        ax.set_yticklabels(corr.columns, fontsize=7)
        ax.set_title("Correlation matrix – monthly dataset")
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "06_monthly_correlation_heatmap.png", dpi=160)
        plt.close(fig)

    # Descriptive statistics.
    daily.describe(include="all").T.to_csv(REPORTS_DIR / "daily_descriptive_statistics.csv")
    monthly.describe(include="all").T.to_csv(REPORTS_DIR / "monthly_descriptive_statistics.csv")


# ----------------------------- 6. FINAL QUALITY REPORT -----------------------------

def write_quality_report(
    raw_nbp: pd.DataFrame,
    raw_ecb: pd.DataFrame,
    raw_hicp: pd.DataFrame,
    clean_nbp: pd.DataFrame,
    clean_ecb: pd.DataFrame,
    clean_hicp: pd.DataFrame,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
) -> None:
    reports = [
        data_quality_report("NBP_raw", raw_nbp),
        data_quality_report("ECB_raw", raw_ecb),
        data_quality_report("Eurostat_raw", raw_hicp),
        data_quality_report("NBP_clean", clean_nbp),
        data_quality_report("ECB_clean", clean_ecb),
        data_quality_report("Eurostat_clean", clean_hicp),
        data_quality_report("daily_dataset", daily),
        data_quality_report("monthly_dataset", monthly),
    ]
    save_json(reports, REPORTS_DIR / "data_quality_report.json")

    # Also provide a readable CSV overview.
    rows = []
    for report in reports:
        for column, details in report["columns_detail"].items():
            rows.append({
                "dataset": report["dataset"],
                "rows": report["rows"],
                "column": column,
                "dtype": details["dtype"],
                "missing_count": details["missing_count"],
                "missing_percent": details["missing_percent"],
                "unique_values": details["unique_values"],
                "duplicate_rows_dataset": report["duplicate_rows"],
            })
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "data_quality_report.csv", index=False)


# ----------------------------- MAIN PIPELINE -----------------------------

def main() -> None:
    log.info("Project started. Period: %s to %s", START_DATE, END_DATE)

    # Download.
    nbp_raw = fetch_all_nbp()
    ecb_raw = fetch_ecb_interest_rate()
    hicp_raw = fetch_eurostat_hicp()

    # Quality checks and cleaning.
    nbp = validate_and_clean_nbp(nbp_raw)
    ecb = validate_ecb(ecb_raw)
    hicp = validate_hicp(hicp_raw)

    nbp.to_csv(PROCESSED_DIR / "nbp_exchange_rates_clean.csv", index=False)
    ecb.to_csv(PROCESSED_DIR / "ecb_interest_rate_clean.csv", index=False)
    hicp.to_csv(PROCESSED_DIR / "eurostat_hicp_clean.csv", index=False)

    # Build daily and monthly datasets.
    daily = make_daily_dataset(nbp, ecb)
    monthly = make_monthly_dataset(nbp, ecb, hicp)

    # Missing data analysis, outliers, imputation demonstration.
    missing_data_analysis(daily, "daily_dataset")
    missing_data_analysis(monthly, "monthly_dataset")
    outlier_analysis(daily)
    demonstrate_imputation(monthly)

    # EDA.
    create_eda_outputs(daily, monthly)

    # Final quality report.
    write_quality_report(
        nbp_raw, ecb_raw, hicp_raw, nbp, ecb, hicp, daily, monthly
    )

    log.info("Project completed successfully.")
    log.info("All outputs saved in: %s", OUTPUT_DIR)
    print(f"\nFinished. Check output folder:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
