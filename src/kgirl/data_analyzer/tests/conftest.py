"""
Pytest fixtures for data analyzer tests.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os


@pytest.fixture
def sample_numeric_df():
    """Create a sample DataFrame with numeric data."""
    np.random.seed(42)
    return pd.DataFrame({
        "id": range(100),
        "value_a": np.random.normal(100, 15, 100),
        "value_b": np.random.normal(50, 10, 100),
        "value_c": np.random.exponential(10, 100),
        "category": np.random.choice(["A", "B", "C"], 100),
    })


@pytest.fixture
def sample_timeseries_df():
    """Create a sample time series DataFrame."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    values = np.cumsum(np.random.randn(100)) + 100

    return pd.DataFrame({
        "date": dates,
        "value": values,
        "category": np.random.choice(["X", "Y"], 100),
    })


@pytest.fixture
def sample_with_missing_df():
    """Create a sample DataFrame with missing values."""
    np.random.seed(42)
    df = pd.DataFrame({
        "id": range(100),
        "value": np.random.normal(100, 15, 100),
        "text": ["text_" + str(i) for i in range(100)],
    })

    # Add some missing values
    df.loc[df.sample(frac=0.1).index, "value"] = np.nan
    df.loc[df.sample(frac=0.05).index, "text"] = None

    return df


@pytest.fixture
def sample_with_outliers_df():
    """Create a sample DataFrame with outliers."""
    np.random.seed(42)
    values = np.random.normal(100, 10, 100)

    # Add outliers
    values[0] = 200  # High outlier
    values[1] = 20   # Low outlier
    values[2] = 250  # Extreme outlier

    return pd.DataFrame({
        "id": range(100),
        "value": values,
    })


@pytest.fixture
def sample_correlated_df():
    """Create a sample DataFrame with correlated columns."""
    np.random.seed(42)
    x = np.random.normal(0, 1, 100)
    y = 2 * x + np.random.normal(0, 0.5, 100)  # Strong positive correlation
    z = -x + np.random.normal(0, 0.3, 100)     # Strong negative correlation
    w = np.random.normal(0, 1, 100)            # No correlation

    return pd.DataFrame({
        "x": x,
        "y": y,
        "z": z,
        "w": w,
    })


@pytest.fixture
def temp_csv_file(sample_numeric_df):
    """Create a temporary CSV file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        sample_numeric_df.to_csv(f, index=False)
        path = f.name

    yield path

    # Cleanup
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def temp_json_file(sample_numeric_df):
    """Create a temporary JSON file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        sample_numeric_df.to_json(f, orient="records")
        path = f.name

    yield path

    # Cleanup
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def temp_db_path():
    """Create a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name

    yield path

    # Cleanup
    if os.path.exists(path):
        os.unlink(path)
