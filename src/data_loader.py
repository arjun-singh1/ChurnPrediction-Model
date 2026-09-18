"""
Data Loader Module for Telco Customer Churn Prediction.

Handles fetching, caching, and loading raw customer dataset from local storage or remote repositories.
"""

import os
import pandas as pd
import requests
from typing import Optional

RAW_DATA_URL: str = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
DEFAULT_RAW_PATH: str = os.path.join("data", "raw", "telco_churn_raw.csv")


def load_raw_data(
    data_path: str = DEFAULT_RAW_PATH,
    url: str = RAW_DATA_URL,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Load raw Telco Customer Churn dataset from local CSV file or download from remote URL.

    Args:
        data_path (str): Local file path to read or save the raw dataset. Defaults to 'data/raw/telco_churn_raw.csv'.
        url (str): Remote public CSV URL mirror. Defaults to IBM Telco repository mirror.
        force_download (bool): If True, re-downloads the dataset regardless of local file existence.

    Returns:
        pd.DataFrame: Loaded raw DataFrame containing 7,043 rows and 21 columns.

    Raises:
        RuntimeError: If download fails and no local cache is available.
    """
    os.makedirs(os.path.dirname(data_path), exist_ok=True)

    if os.path.exists(data_path) and not force_download:
        print(f"[data_loader] Loading raw data from local cache: {data_path}")
        df = pd.read_csv(data_path)
    else:
        print(f"[data_loader] Downloading dataset from remote mirror: {url}")
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            with open(data_path, "w", encoding="utf-8") as f:
                f.write(response.text)
            print(f"[data_loader] Successfully saved dataset to: {data_path}")
            df = pd.read_csv(data_path)
        except Exception as e:
            if os.path.exists(data_path):
                print(f"[data_loader] Warning: Remote download failed ({e}). Fallback to local cache.")
                df = pd.read_csv(data_path)
            else:
                raise RuntimeError(f"Failed to fetch dataset from {url}: {e}")

    print(f"[data_loader] Dataset loaded successfully. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    df_test = load_raw_data()
    print("Columns:", df_test.columns.tolist())
