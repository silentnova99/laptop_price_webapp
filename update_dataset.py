import argparse
import urllib.request
from pathlib import Path

import pandas as pd

DATA_PATH = Path("laptop_price1.csv")
LIVE_URL = "https://raw.githubusercontent.com/sohaibdevv/laptop-prices-assignment/main/laptop_prices.csv"
LIVE_PATH = Path("laptop_prices_2026.csv")
MERGED_PATH = Path("laptop_price1_2026.csv")
CONVERSION_EUR_TO_INR = 90.0
CONVERSION_USD_TO_EUR = 0.92


def add_price_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "Price_INR" not in df.columns:
        df["Price_INR"] = (
            pd.to_numeric(df["Price_euros"], errors="coerce") * CONVERSION_EUR_TO_INR
        ).round(0).astype("Int64")
    if "DataYear" not in df.columns:
        df["DataYear"] = 2026
    return df


def download_live_dataset(url: str, target: Path) -> Path:
    print(f"Downloading live dataset from {url}")
    response = urllib.request.urlopen(url, timeout=20)
    target.write_bytes(response.read())
    print(f"Saved live dataset to {target}")
    return target


def load_live_dataset(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="latin1")
    except Exception:
        df = pd.read_csv(path, encoding="latin1", engine="python")
    return df


def normalize_live_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.rename(
        columns={
            "Brand": "Company",
            "Model": "Product",
            "CPU": "Cpu",
            "RAM_GB": "Ram",
            "Storage_GB": "Memory",
            "GPU": "Gpu",
            "Price_USD": "Price_USD",
            "Category": "TypeName",
        }
    )

    for col in ["Ram", "Memory"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(".0", "", regex=False).fillna("") + "GB"

    df["Weight"] = pd.NA
    if "Price_USD" in df.columns:
        df["Price_euros"] = pd.to_numeric(df["Price_USD"], errors="coerce") * CONVERSION_USD_TO_EUR
    df = add_price_columns(df)

    needed = [
        "Company",
        "Product",
        "TypeName",
        "Cpu",
        "Ram",
        "Memory",
        "Gpu",
        "Weight",
        "Price_euros",
        "Price_INR",
        "DataYear",
    ]
    for col in needed:
        if col not in df.columns:
            df[col] = pd.NA
    return df[needed]


def merge_live_dataset(base_path: Path, live_path: Path, output_path: Path) -> Path:
    base_df = pd.read_csv(base_path, encoding="latin1")
    base_df = add_price_columns(base_df)

    live_df = load_live_dataset(live_path)
    normalized = normalize_live_dataset(live_df)

    merged = pd.concat([base_df, normalized], ignore_index=True, sort=False)
    merged.to_csv(output_path, index=False)
    print(f"Saved merged dataset to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Update or import live 2026 laptop pricing data.")
    parser.add_argument(
        "--fetch-live",
        action="store_true",
        help="Download the live 2026 dataset from the public GitHub source.",
    )
    parser.add_argument(
        "--merge-live",
        action="store_true",
        help="Normalize the downloaded live dataset and merge it with the original dataset.",
    )
    args = parser.parse_args()

    if args.fetch_live:
        download_live_dataset(LIVE_URL, LIVE_PATH)

    if args.merge_live:
        if not LIVE_PATH.exists():
            print(f"Live dataset file {LIVE_PATH} not found. Use --fetch-live first.")
            return
        merge_live_dataset(DATA_PATH, LIVE_PATH, MERGED_PATH)

    if not args.fetch_live and not args.merge_live:
        df = pd.read_csv(DATA_PATH, encoding="latin1")
        df = add_price_columns(df)
        df.to_csv(DATA_PATH, index=False)
        print(f"Updated {DATA_PATH} with Price_INR and DataYear columns.")


if __name__ == "__main__":
    main()
