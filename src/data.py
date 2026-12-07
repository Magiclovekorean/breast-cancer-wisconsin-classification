from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def download_dataset() -> None:
    output_dir = Path("data")
    output_file_path = output_dir / "data.csv"
    if not output_file_path.exists():
        print("Dataset not found, downloading it")
        output_dir.mkdir(parents=True, exist_ok=True)
        kagglehub.dataset_download(
            handle="uciml/breast-cancer-wisconsin-data",
            output_dir=str(output_dir),
        )
        print("Data downloaded successfully")
    else:
        print("Dataset already downloaded. Skipping download")


def load_dataset() -> pd.DataFrame:
    return pd.read_csv("data/data.csv")


def preprocess_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.drop(columns=["id", "Unnamed: 32"])
    df = df.dropna()
    df = df.drop_duplicates()
    df = df.replace({"diagnosis": {"M": 1, "B": 0}})

    return df


def split_data(df: pd.DataFrame, RANDOM_STATE_SHUFFLE: int):
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE_SHUFFLE, test_size=0.2
    )
    return X_train, X_test, y_train, y_test


def scale_data(
    X_train_pandas: pd.DataFrame,
    X_test_pandas: pd.DataFrame,
    y_train_pandas: pd.Series,
    y_test_pandas: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    # Convert dataframes and series to np arrays
    X_train = X_train_pandas.to_numpy()
    X_test = X_test_pandas.to_numpy()
    y_train = y_train_pandas.to_numpy()
    y_test = y_test_pandas.to_numpy()

    # Scale using standard scaler
    # X_train, X_test wrapped in np.asarray so pyright knows these are ndarrays
    scaler = StandardScaler()
    X_train = np.asarray(scaler.fit_transform(X_train_pandas))
    X_test = np.asarray(scaler.transform(X_test_pandas))

    return X_train, X_test, y_train, y_test, scaler
