"""
Correlation analysis engine.
"""

from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from ..models.schemas import CorrelationResult


class CorrelationEngine:
    """Engine for computing correlations between variables."""

    def correlation_matrix(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "pearson",
    ) -> Dict[str, Any]:
        """
        Compute correlation matrix for numeric columns.

        Args:
            df: DataFrame
            columns: Columns to include (numeric only, all if None)
            method: 'pearson', 'spearman', or 'kendall'

        Returns:
            Dictionary with correlation matrix and metadata
        """
        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        if len(numeric_df.columns) < 2:
            return {
                "matrix": {},
                "columns": [],
                "method": method,
                "error": "Need at least 2 numeric columns",
            }

        # Compute correlation matrix
        corr_matrix = numeric_df.corr(method=method)

        return {
            "matrix": corr_matrix.to_dict(),
            "columns": corr_matrix.columns.tolist(),
            "method": method,
        }

    def pairwise_correlations(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        threshold: float = 0.0,
        include_p_values: bool = True,
    ) -> List[CorrelationResult]:
        """
        Compute pairwise correlations with significance tests.

        Args:
            df: DataFrame
            columns: Columns to include (all numeric if None)
            threshold: Minimum absolute correlation to include
            include_p_values: Whether to compute p-values

        Returns:
            List of CorrelationResult objects sorted by absolute correlation
        """
        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number])

        if columns:
            columns = [c for c in columns if c in numeric_df.columns]
            numeric_df = numeric_df[columns]

        cols = numeric_df.columns.tolist()
        results = []

        for i, col1 in enumerate(cols):
            for col2 in cols[i+1:]:
                # Get non-null pairs
                mask = ~(numeric_df[col1].isna() | numeric_df[col2].isna())
                x = numeric_df.loc[mask, col1]
                y = numeric_df.loc[mask, col2]

                if len(x) < 3:
                    continue

                # Pearson correlation
                pearson_r, pearson_p = scipy_stats.pearsonr(x, y)

                # Spearman correlation
                spearman_r, spearman_p = scipy_stats.spearmanr(x, y)

                if abs(pearson_r) >= threshold or abs(spearman_r) >= threshold:
                    results.append(CorrelationResult(
                        column1=col1,
                        column2=col2,
                        pearson=float(pearson_r),
                        spearman=float(spearman_r),
                        p_value=float(pearson_p) if include_p_values else None,
                    ))

        # Sort by absolute Pearson correlation
        results.sort(key=lambda r: abs(r.pearson or 0), reverse=True)

        return results

    def find_strong_correlations(
        self,
        df: pd.DataFrame,
        threshold: float = 0.7,
    ) -> List[CorrelationResult]:
        """
        Find strongly correlated pairs.

        Args:
            df: DataFrame
            threshold: Minimum absolute correlation threshold

        Returns:
            List of CorrelationResult for strongly correlated pairs
        """
        return self.pairwise_correlations(df, threshold=threshold)

    def correlation_with_target(
        self,
        df: pd.DataFrame,
        target: str,
        method: str = "pearson",
    ) -> List[Tuple[str, float, float]]:
        """
        Compute correlation of all columns with a target column.

        Args:
            df: DataFrame
            target: Target column name
            method: Correlation method

        Returns:
            List of (column, correlation, p_value) tuples sorted by abs correlation
        """
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found")

        numeric_df = df.select_dtypes(include=[np.number])

        if target not in numeric_df.columns:
            raise ValueError(f"Target column '{target}' must be numeric")

        results = []
        target_series = numeric_df[target]

        for col in numeric_df.columns:
            if col == target:
                continue

            # Get non-null pairs
            mask = ~(target_series.isna() | numeric_df[col].isna())
            x = target_series[mask]
            y = numeric_df[col][mask]

            if len(x) < 3:
                continue

            if method == "pearson":
                corr, p_value = scipy_stats.pearsonr(x, y)
            elif method == "spearman":
                corr, p_value = scipy_stats.spearmanr(x, y)
            else:
                corr, p_value = scipy_stats.kendalltau(x, y)

            results.append((col, float(corr), float(p_value)))

        # Sort by absolute correlation
        results.sort(key=lambda r: abs(r[1]), reverse=True)

        return results

    def categorical_correlation(
        self,
        df: pd.DataFrame,
        cat_column: str,
        num_column: str,
    ) -> Dict[str, Any]:
        """
        Analyze relationship between categorical and numeric columns.
        Uses ANOVA/Kruskal-Wallis tests.

        Args:
            df: DataFrame
            cat_column: Categorical column name
            num_column: Numeric column name

        Returns:
            Dictionary with test results
        """
        if cat_column not in df.columns or num_column not in df.columns:
            raise ValueError("Column not found")

        # Group by categorical column
        groups = []
        group_names = []
        for name, group in df.groupby(cat_column)[num_column]:
            values = group.dropna()
            if len(values) > 0:
                groups.append(values.values)
                group_names.append(str(name))

        if len(groups) < 2:
            return {
                "error": "Need at least 2 groups",
                "cat_column": cat_column,
                "num_column": num_column,
            }

        # ANOVA
        try:
            f_stat, anova_p = scipy_stats.f_oneway(*groups)
            anova_result = {
                "f_statistic": float(f_stat),
                "p_value": float(anova_p),
                "significant": anova_p < 0.05,
            }
        except Exception:
            anova_result = None

        # Kruskal-Wallis (non-parametric)
        try:
            h_stat, kruskal_p = scipy_stats.kruskal(*groups)
            kruskal_result = {
                "h_statistic": float(h_stat),
                "p_value": float(kruskal_p),
                "significant": kruskal_p < 0.05,
            }
        except Exception:
            kruskal_result = None

        # Group statistics
        group_stats = {
            name: {
                "mean": float(np.mean(group)),
                "std": float(np.std(group)),
                "count": len(group),
            }
            for name, group in zip(group_names, groups)
        }

        return {
            "cat_column": cat_column,
            "num_column": num_column,
            "anova": anova_result,
            "kruskal_wallis": kruskal_result,
            "group_stats": group_stats,
            "effect_size": self._compute_effect_size(groups) if len(groups) >= 2 else None,
        }

    def _compute_effect_size(self, groups: List[np.ndarray]) -> float:
        """Compute eta-squared effect size."""
        all_values = np.concatenate(groups)
        grand_mean = np.mean(all_values)
        ss_total = np.sum((all_values - grand_mean) ** 2)

        if ss_total == 0:
            return 0.0

        ss_between = sum(
            len(g) * (np.mean(g) - grand_mean) ** 2
            for g in groups
        )

        return float(ss_between / ss_total)


def compute_correlations(
    df: pd.DataFrame,
    threshold: float = 0.0,
) -> List[CorrelationResult]:
    """
    Convenience function to compute correlations.

    Args:
        df: DataFrame
        threshold: Minimum absolute correlation to include

    Returns:
        List of CorrelationResult objects
    """
    engine = CorrelationEngine()
    return engine.pairwise_correlations(df, threshold=threshold)
