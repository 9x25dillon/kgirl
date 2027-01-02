"""
Anomaly and outlier detection engine.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from ..models.schemas import AnomalyResult


class AnomalyDetector:
    """Detector for finding outliers and anomalies in data."""

    def detect_zscore(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        threshold: float = 3.0,
    ) -> List[AnomalyResult]:
        """
        Detect outliers using z-score method.

        Args:
            df: DataFrame
            columns: Columns to check (all numeric if None)
            threshold: Z-score threshold (default 3.0)

        Returns:
            List of AnomalyResult objects
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        results = []

        for col in numeric_df.columns:
            series = numeric_df[col]
            mean = series.mean()
            std = series.std()

            if std == 0 or pd.isna(std):
                continue

            z_scores = np.abs((series - mean) / std)
            outlier_mask = z_scores > threshold

            for idx in series[outlier_mask].index:
                results.append(AnomalyResult(
                    row_index=int(idx),
                    column=col,
                    value=float(series[idx]),
                    score=float(z_scores[idx]),
                    method="zscore",
                    threshold=threshold,
                ))

        return results

    def detect_iqr(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        multiplier: float = 1.5,
    ) -> List[AnomalyResult]:
        """
        Detect outliers using IQR method.

        Args:
            df: DataFrame
            columns: Columns to check (all numeric if None)
            multiplier: IQR multiplier (default 1.5)

        Returns:
            List of AnomalyResult objects
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        results = []

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) == 0:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                continue

            lower = q1 - multiplier * iqr
            upper = q3 + multiplier * iqr

            outlier_mask = (numeric_df[col] < lower) | (numeric_df[col] > upper)

            for idx in numeric_df[outlier_mask].index:
                value = numeric_df[col][idx]
                if pd.isna(value):
                    continue

                # Compute score as distance from nearest bound in IQR units
                if value < lower:
                    score = (lower - value) / iqr
                else:
                    score = (value - upper) / iqr

                results.append(AnomalyResult(
                    row_index=int(idx),
                    column=col,
                    value=float(value),
                    score=float(score),
                    method="iqr",
                    threshold=multiplier,
                ))

        return results

    def detect_isolation_forest(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        contamination: float = 0.1,
        random_state: int = 42,
    ) -> List[AnomalyResult]:
        """
        Detect outliers using Isolation Forest algorithm.

        Args:
            df: DataFrame
            columns: Columns to use (all numeric if None)
            contamination: Expected proportion of outliers
            random_state: Random seed

        Returns:
            List of AnomalyResult objects
        """
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            raise ImportError("scikit-learn required for Isolation Forest")

        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        # Handle missing values
        numeric_df = numeric_df.dropna()

        if len(numeric_df) < 10 or len(numeric_df.columns) == 0:
            return []

        # Fit isolation forest
        clf = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )

        predictions = clf.fit_predict(numeric_df)
        scores = -clf.score_samples(numeric_df)  # Higher = more anomalous

        results = []
        for i, (idx, row) in enumerate(numeric_df.iterrows()):
            if predictions[i] == -1:  # Outlier
                # Report the column with highest contribution to anomaly
                max_col = row.abs().idxmax()
                results.append(AnomalyResult(
                    row_index=int(idx),
                    column=max_col,
                    value=float(row[max_col]),
                    score=float(scores[i]),
                    method="isolation_forest",
                    threshold=contamination,
                ))

        return results

    def detect_mad(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        threshold: float = 3.5,
    ) -> List[AnomalyResult]:
        """
        Detect outliers using Median Absolute Deviation (MAD).
        More robust than z-score for non-normal distributions.

        Args:
            df: DataFrame
            columns: Columns to check (all numeric if None)
            threshold: Modified z-score threshold

        Returns:
            List of AnomalyResult objects
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        results = []

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) == 0:
                continue

            median = series.median()
            mad = np.median(np.abs(series - median))

            if mad == 0:
                continue

            # Modified z-score
            modified_z = 0.6745 * (numeric_df[col] - median) / mad

            outlier_mask = np.abs(modified_z) > threshold

            for idx in numeric_df[outlier_mask].index:
                value = numeric_df[col][idx]
                if pd.isna(value):
                    continue

                results.append(AnomalyResult(
                    row_index=int(idx),
                    column=col,
                    value=float(value),
                    score=float(abs(modified_z[idx])),
                    method="mad",
                    threshold=threshold,
                ))

        return results

    def detect(
        self,
        df: pd.DataFrame,
        method: str = "zscore",
        columns: Optional[List[str]] = None,
        threshold: float = 3.0,
        **kwargs,
    ) -> List[AnomalyResult]:
        """
        Detect anomalies using specified method.

        Args:
            df: DataFrame
            method: Detection method ('zscore', 'iqr', 'isolation', 'mad')
            columns: Columns to check
            threshold: Detection threshold
            **kwargs: Additional method-specific arguments

        Returns:
            List of AnomalyResult objects
        """
        methods = {
            "zscore": self.detect_zscore,
            "iqr": self.detect_iqr,
            "isolation": self.detect_isolation_forest,
            "mad": self.detect_mad,
        }

        if method not in methods:
            raise ValueError(f"Unknown method: {method}. Supported: {list(methods.keys())}")

        detector = methods[method]

        if method == "isolation":
            return detector(df, columns, contamination=kwargs.get("contamination", 0.1))
        elif method == "iqr":
            return detector(df, columns, multiplier=threshold / 2)  # Approximate conversion
        else:
            return detector(df, columns, threshold=threshold)

    def summary(
        self,
        anomalies: List[AnomalyResult],
        df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Generate summary of detected anomalies.

        Args:
            anomalies: List of detected anomalies
            df: Original DataFrame

        Returns:
            Summary dictionary
        """
        if not anomalies:
            return {
                "total_anomalies": 0,
                "affected_rows": 0,
                "affected_columns": [],
                "by_column": {},
            }

        # Group by column
        by_column: Dict[str, List[AnomalyResult]] = {}
        affected_rows = set()

        for a in anomalies:
            affected_rows.add(a.row_index)
            if a.column not in by_column:
                by_column[a.column] = []
            by_column[a.column].append(a)

        return {
            "total_anomalies": len(anomalies),
            "affected_rows": len(affected_rows),
            "affected_rows_ratio": len(affected_rows) / len(df) if len(df) > 0 else 0,
            "affected_columns": list(by_column.keys()),
            "by_column": {
                col: {
                    "count": len(items),
                    "avg_score": np.mean([i.score for i in items]),
                    "max_score": max(i.score for i in items),
                }
                for col, items in by_column.items()
            },
        }


def detect_anomalies(
    df: pd.DataFrame,
    method: str = "zscore",
    threshold: float = 3.0,
    columns: Optional[List[str]] = None,
) -> List[AnomalyResult]:
    """
    Convenience function to detect anomalies.

    Args:
        df: DataFrame
        method: Detection method
        threshold: Detection threshold
        columns: Columns to check

    Returns:
        List of AnomalyResult objects
    """
    detector = AnomalyDetector()
    return detector.detect(df, method, columns, threshold)
