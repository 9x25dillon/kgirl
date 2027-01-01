"""
Data validation and cleaning utilities.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np


@dataclass
class ValidationIssue:
    """Represents a validation issue found in the data."""
    column: Optional[str]
    issue_type: str  # missing, duplicate, type_mismatch, outlier, inconsistent
    severity: str  # info, warning, error
    description: str
    affected_rows: int = 0
    sample_values: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "description": self.description,
            "affected_rows": self.affected_rows,
            "sample_values": self.sample_values[:5],  # Limit samples
        }


@dataclass
class ValidationReport:
    """Complete validation report for a DataFrame."""
    is_valid: bool
    total_rows: int
    total_columns: int
    issues: List[ValidationIssue] = field(default_factory=list)
    warnings: int = 0
    errors: int = 0

    def add_issue(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)
        if issue.severity == "warning":
            self.warnings += 1
        elif issue.severity == "error":
            self.errors += 1
            self.is_valid = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "issues": [i.to_dict() for i in self.issues],
            "warnings": self.warnings,
            "errors": self.errors,
        }


class DataValidator:
    """Validates DataFrames for common data quality issues."""

    def __init__(
        self,
        max_missing_ratio: float = 0.5,
        max_duplicate_ratio: float = 0.1,
        check_types: bool = True,
        check_outliers: bool = True,
    ):
        """
        Initialize validator.

        Args:
            max_missing_ratio: Max ratio of missing values before warning
            max_duplicate_ratio: Max ratio of duplicate rows before warning
            check_types: Whether to check for type inconsistencies
            check_outliers: Whether to check for statistical outliers
        """
        self.max_missing_ratio = max_missing_ratio
        self.max_duplicate_ratio = max_duplicate_ratio
        self.check_types = check_types
        self.check_outliers = check_outliers

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """
        Validate a DataFrame.

        Args:
            df: DataFrame to validate

        Returns:
            ValidationReport with all issues found
        """
        report = ValidationReport(
            is_valid=True,
            total_rows=len(df),
            total_columns=len(df.columns),
        )

        # Check for empty DataFrame
        if len(df) == 0:
            report.add_issue(ValidationIssue(
                column=None,
                issue_type="empty",
                severity="error",
                description="DataFrame is empty",
            ))
            return report

        # Run all checks
        self._check_missing_values(df, report)
        self._check_duplicates(df, report)

        if self.check_types:
            self._check_type_consistency(df, report)

        if self.check_outliers:
            self._check_outliers(df, report)

        self._check_column_names(df, report)

        return report

    def _check_missing_values(self, df: pd.DataFrame, report: ValidationReport) -> None:
        """Check for missing values in each column."""
        for col in df.columns:
            missing_count = df[col].isna().sum()
            missing_ratio = missing_count / len(df)

            if missing_ratio > 0:
                severity = "error" if missing_ratio > self.max_missing_ratio else "warning"
                if missing_ratio > 0.01:  # Only report if > 1%
                    report.add_issue(ValidationIssue(
                        column=col,
                        issue_type="missing",
                        severity=severity,
                        description=f"{missing_ratio:.1%} missing values ({missing_count} rows)",
                        affected_rows=missing_count,
                    ))

    def _check_duplicates(self, df: pd.DataFrame, report: ValidationReport) -> None:
        """Check for duplicate rows."""
        dup_count = df.duplicated().sum()
        dup_ratio = dup_count / len(df)

        if dup_ratio > 0:
            severity = "warning" if dup_ratio > self.max_duplicate_ratio else "info"
            report.add_issue(ValidationIssue(
                column=None,
                issue_type="duplicate",
                severity=severity,
                description=f"{dup_ratio:.1%} duplicate rows ({dup_count} rows)",
                affected_rows=dup_count,
            ))

    def _check_type_consistency(self, df: pd.DataFrame, report: ValidationReport) -> None:
        """Check for type inconsistencies in object columns."""
        for col in df.select_dtypes(include=["object"]).columns:
            # Check if column has mixed types
            types = df[col].dropna().apply(type).unique()
            if len(types) > 1:
                type_names = [t.__name__ for t in types]
                report.add_issue(ValidationIssue(
                    column=col,
                    issue_type="type_mismatch",
                    severity="warning",
                    description=f"Mixed types found: {', '.join(type_names)}",
                    sample_values=df[col].dropna().head(5).tolist(),
                ))

    def _check_outliers(self, df: pd.DataFrame, report: ValidationReport) -> None:
        """Check for statistical outliers in numeric columns."""
        for col in df.select_dtypes(include=[np.number]).columns:
            series = df[col].dropna()
            if len(series) < 10:
                continue

            # Use IQR method
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = series[(series < lower) | (series > upper)]
            outlier_ratio = len(outliers) / len(series)

            if outlier_ratio > 0.01:  # More than 1% outliers
                report.add_issue(ValidationIssue(
                    column=col,
                    issue_type="outlier",
                    severity="info",
                    description=f"{outlier_ratio:.1%} potential outliers ({len(outliers)} rows)",
                    affected_rows=len(outliers),
                    sample_values=outliers.head(5).tolist(),
                ))

    def _check_column_names(self, df: pd.DataFrame, report: ValidationReport) -> None:
        """Check for problematic column names."""
        for col in df.columns:
            issues = []

            # Check for whitespace
            if col != col.strip():
                issues.append("has leading/trailing whitespace")

            # Check for special characters
            if not col.replace("_", "").replace("-", "").isalnum():
                issues.append("contains special characters")

            # Check for duplicates (case-insensitive)
            lower_cols = [c.lower() for c in df.columns]
            if lower_cols.count(col.lower()) > 1:
                issues.append("has case-insensitive duplicate")

            if issues:
                report.add_issue(ValidationIssue(
                    column=col,
                    issue_type="inconsistent",
                    severity="info",
                    description=f"Column name {', '.join(issues)}",
                ))


def validate_data(df: pd.DataFrame) -> ValidationReport:
    """
    Convenience function to validate a DataFrame.

    Args:
        df: DataFrame to validate

    Returns:
        ValidationReport
    """
    validator = DataValidator()
    return validator.validate(df)


class DataCleaner:
    """Utilities for cleaning DataFrames."""

    @staticmethod
    def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean column names by:
        - Stripping whitespace
        - Converting to lowercase
        - Replacing spaces with underscores
        """
        df = df.copy()
        df.columns = [
            col.strip().lower().replace(" ", "_").replace("-", "_")
            for col in df.columns
        ]
        return df

    @staticmethod
    def remove_duplicates(df: pd.DataFrame, keep: str = "first") -> Tuple[pd.DataFrame, int]:
        """
        Remove duplicate rows.

        Returns:
            Tuple of (cleaned DataFrame, number of removed rows)
        """
        original_len = len(df)
        df = df.drop_duplicates(keep=keep)
        removed = original_len - len(df)
        return df, removed

    @staticmethod
    def fill_missing(
        df: pd.DataFrame,
        strategy: str = "auto",
        fill_value: Any = None,
    ) -> pd.DataFrame:
        """
        Fill missing values.

        Args:
            df: DataFrame to fill
            strategy: 'auto', 'mean', 'median', 'mode', 'constant', 'forward', 'backward'
            fill_value: Value to use for 'constant' strategy

        Returns:
            DataFrame with filled values
        """
        df = df.copy()

        for col in df.columns:
            if df[col].isna().sum() == 0:
                continue

            if strategy == "auto":
                # Choose strategy based on dtype
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "")
            elif strategy == "mean":
                df[col] = df[col].fillna(df[col].mean())
            elif strategy == "median":
                df[col] = df[col].fillna(df[col].median())
            elif strategy == "mode":
                mode = df[col].mode()
                df[col] = df[col].fillna(mode.iloc[0] if len(mode) > 0 else fill_value)
            elif strategy == "constant":
                df[col] = df[col].fillna(fill_value)
            elif strategy == "forward":
                df[col] = df[col].ffill()
            elif strategy == "backward":
                df[col] = df[col].bfill()

        return df

    @staticmethod
    def convert_types(df: pd.DataFrame, type_map: Dict[str, str]) -> pd.DataFrame:
        """
        Convert column types.

        Args:
            df: DataFrame
            type_map: Dict mapping column names to target types

        Returns:
            DataFrame with converted types
        """
        df = df.copy()

        for col, dtype in type_map.items():
            if col not in df.columns:
                continue

            try:
                if dtype == "datetime":
                    df[col] = pd.to_datetime(df[col])
                elif dtype == "category":
                    df[col] = df[col].astype("category")
                else:
                    df[col] = df[col].astype(dtype)
            except (ValueError, TypeError):
                pass  # Keep original type if conversion fails

        return df
