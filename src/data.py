"""Dataset downloading, loading and preprocessing."""

from pathlib import Path
from typing import cast

import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def download_dataset(dataset_output_dir: Path) -> None:
    """Downloads breast Cancer Wisconsin dataset if not downloaded.

    Args:
        dataset_output_dir: The directory path where the dataset should be saved.

    Raises:
        RuntimeError: An error occurred downloading the dataset.
    """
    if not dataset_output_dir.exists():
        try:
            print("Dataset not found, downloading it")
            dataset_output_dir.mkdir(parents=True, exist_ok=True)
            kagglehub.dataset_download(
                handle="uciml/breast-cancer-wisconsin-data",
                output_dir=str(dataset_output_dir),
            )
            print("Data downloaded successfully")
        except Exception as err:
            raise RuntimeError(
                f"There was an error downloading the data: {err}"
            ) from err
    else:
        print("Dataset already downloaded. Skipping download")


def load_dataset(dataset_output_dir: Path) -> pd.DataFrame:
    """Loads dataset into a pandas DataFrame.

    Args:
        dataset_output_dir: The directory path where the dataset is saved.

    Returns:
        Loaded pandas DataFrame containing the complete dataset.
    """
    return pd.read_csv(dataset_output_dir)


def preprocess_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Removes unused columns and rows and encodes target labels as numerical values.

    Args:
        df: The DataFrame containing the dataset.

    Returns:
        Preprocessed dataset in form of DataFrame.
    """
    df = df.drop(columns=["id", "Unnamed: 32"])
    df = df.dropna()
    df = df.drop_duplicates()
    df = df.replace({"diagnosis": {"M": 1, "B": 0}})

    return df


def split_data(
    df: pd.DataFrame, random_state_shuffle: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits data into training and testing sets, separating features and targets.

    Args:
        df: The DataFrame containing the preprocessed dataset.
        random_state_shuffle: Random seed for shuffling the dataset, ensures reproducibility.

    Returns:
        Split data into X(features) and y(targets), separated into train and test sets:
            X_train: Input features for training set.
            X_test: Input features for testing set.
            y_train: Target labels for training set.
            y_test: Target labels for testing set.
    """
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state_shuffle, test_size=0.2
    )
    X_train = cast(pd.DataFrame, X_train)
    X_test = cast(pd.DataFrame, X_test)
    y_train = cast(pd.Series, y_train)
    y_test = cast(pd.Series, y_test)
    return X_train, X_test, y_train, y_test


def scale_data(
    X_train_pandas: pd.DataFrame,
    X_test_pandas: pd.DataFrame,
    y_train_pandas: pd.Series,
    y_test_pandas: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Convert features and targets to numpy arrays and standarize the data.

    Args:
        X_train_pandas: Pandas DataFrame containing X_train. Named X_train_pandas to avoid conflicts with python typing.
        X_test_pandas: Pandas DataFrame containing X_test. Named X_test_pandas to avoid conflicts with python typing.
        y_train_pandas: Pandas DataFrame containing y_train. Named y_train_pandas to avoid conflicts with python typing.
        y_test_pandas: Pandas DataFrame containing y_test. Named y_test_pandas to avoid conflicts with python typing.

    Returns:
        Numpy converted and scaled features and targets:
            X_train: Input features for training set.
            X_test: Input features for testing set.
            y_train: Target labels for training set.
            y_test: Target labels for testing set.
        Scaler: StandardScaler object used to scale new features.
    """

    # Convert dataframes and series to np arrays
    y_train = y_train_pandas.to_numpy()
    y_test = y_test_pandas.to_numpy()

    # Scale using standard scaler
    # X_train, X_test wrapped in np.asarray so pyright knows these are ndarrays
    scaler = StandardScaler()
    X_train = np.asarray(scaler.fit_transform(X_train_pandas))
    X_test = np.asarray(scaler.transform(X_test_pandas))

    return X_train, X_test, y_train, y_test, scaler
