"""
Tests for data ingestion.
"""

import pytest
import pandas as pd
import numpy as np

from kgirl.data_analyzer.ingestion import load_data, detect_schema, validate_data
from kgirl.data_analyzer.ingestion.loaders import DataLoaderFactory


class TestDataLoaders:
    """Tests for data loading."""

    def test_load_csv(self, temp_csv_file):
        """Test loading CSV file."""
        df = load_data(temp_csv_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100
        assert "id" in df.columns

    def test_load_json(self, temp_json_file):
        """Test loading JSON file."""
        df = load_data(temp_json_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100

    def test_detect_format(self):
        """Test format detection."""
        assert DataLoaderFactory.detect_format("test.csv") == "csv"
        assert DataLoaderFactory.detect_format("test.json") == "json"
        assert DataLoaderFactory.detect_format("test.parquet") == "parquet"
        assert DataLoaderFactory.detect_format("test.xlsx") == "xlsx"

    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_data("/nonexistent/path/file.csv")

    def test_unsupported_format(self, tmp_path):
        """Test loading unsupported format raises error."""
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("test")

        with pytest.raises(ValueError):
            load_data(bad_file)


class TestSchemaDetector:
    """Tests for schema detection."""

    def test_detect_numeric_columns(self, sample_numeric_df):
        """Test detecting numeric column types."""
        schema = detect_schema(sample_numeric_df)

        # Find value_a column info
        value_a = next(c for c in schema if c.name == "value_a")
        assert "float" in value_a.dtype.lower() or "int" in value_a.dtype.lower()
        assert value_a.mean_value is not None

    def test_detect_categorical_columns(self, sample_numeric_df):
        """Test detecting categorical columns."""
        schema = detect_schema(sample_numeric_df)

        category = next(c for c in schema if c.name == "category")
        assert category.dtype in ("object", "str")      # pandas 3 calls text columns "str"
        assert category.unique_count == 3

    def test_detect_null_counts(self, sample_with_missing_df):
        """Test detecting missing values."""
        schema = detect_schema(sample_with_missing_df)

        value_col = next(c for c in schema if c.name == "value")
        assert value_col.null_count > 0
        assert value_col.nullable == True


class TestDataValidator:
    """Tests for data validation."""

    def test_validate_clean_data(self, sample_numeric_df):
        """Test validating clean data."""
        report = validate_data(sample_numeric_df)
        assert report.is_valid
        assert report.total_rows == 100

    def test_validate_missing_values(self, sample_with_missing_df):
        """Test detecting missing values."""
        report = validate_data(sample_with_missing_df)
        # Should have warning about missing values
        missing_issues = [i for i in report.issues if i.issue_type == "missing"]
        assert len(missing_issues) > 0

    def test_validate_empty_dataframe(self):
        """Test validating empty DataFrame."""
        df = pd.DataFrame()
        report = validate_data(df)
        assert not report.is_valid
        assert report.errors > 0

    def test_validate_with_duplicates(self, sample_numeric_df):
        """Test detecting duplicate rows."""
        # Add duplicates
        df = pd.concat([sample_numeric_df, sample_numeric_df.head(10)])
        report = validate_data(df)

        dup_issues = [i for i in report.issues if i.issue_type == "duplicate"]
        assert len(dup_issues) > 0
