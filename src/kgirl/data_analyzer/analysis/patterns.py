"""
Pattern discovery engine - integrates with existing kgirl analysis engines.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np


class PatternEngine:
    """Engine for discovering patterns in data, leveraging kgirl's existing engines."""

    def __init__(self):
        """Initialize pattern engine with optional kgirl engine integration."""
        self._entropy_analyzer = None
        self._fractal_resonator = None
        self._entropy_engine = None
        self._motif_engine = None

        # Try to import existing kgirl engines
        try:
            from kgirl.models.neuro_symbolic_engine import EntropyAnalyzer, FractalResonator
            self._entropy_analyzer = EntropyAnalyzer()
            self._fractal_resonator = FractalResonator()
        except ImportError:
            pass

        try:
            from kgirl.models.entropy_engine import entropy_engine
            self._entropy_engine = entropy_engine
        except ImportError:
            pass

        try:
            from kgirl.models.motif_engine import motif_engine
            self._motif_engine = motif_engine
        except ImportError:
            pass

    def entropy_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute entropy for each column.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with entropy values per column
        """
        results = {}

        for col in df.columns:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            # Use kgirl's entropy analyzer if available
            if self._entropy_analyzer:
                entropy = self._entropy_analyzer.measure(series.astype(str).str.cat(sep=" "))
            else:
                # Fallback: compute Shannon entropy
                entropy = self._compute_entropy(series)

            results[col] = {
                "entropy": float(entropy),
                "normalized_entropy": float(entropy / np.log2(len(series))) if len(series) > 1 else 0,
                "unique_ratio": float(series.nunique() / len(series)),
            }

        # Overall entropy
        results["_overall"] = {
            "mean_entropy": float(np.mean([r["entropy"] for r in results.values() if "_" not in str(r)])),
            "max_entropy_column": max(
                [(k, v["entropy"]) for k, v in results.items() if not k.startswith("_")],
                key=lambda x: x[1],
                default=(None, 0)
            )[0],
        }

        return results

    def _compute_entropy(self, series: pd.Series) -> float:
        """Compute Shannon entropy for a series."""
        value_counts = series.value_counts()
        total = len(series)
        probabilities = value_counts / total
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return float(entropy)

    def fractal_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze fractal patterns in data using kgirl's FractalResonator.

        Args:
            df: DataFrame to analyze

        Returns:
            Fractal analysis results
        """
        results = {}

        # Analyze each column
        for col in df.columns:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            if self._fractal_resonator:
                # Use kgirl's fractal analysis
                cascade = self._fractal_resonator.cascade(series.astype(str).str.cat(sep=" "))
                results[col] = cascade
            else:
                # Fallback: simple self-similarity analysis
                results[col] = self._simple_fractal_analysis(series)

        return results

    def _simple_fractal_analysis(self, series: pd.Series) -> Dict[str, Any]:
        """Simple fractal-like analysis when kgirl engines not available."""
        values = series.values
        n = len(values)

        if n < 10:
            return {"error": "Need at least 10 data points"}

        # Multi-scale analysis
        scales = [2, 4, 8, 16]
        scale_stats = []

        for scale in scales:
            if scale > n // 2:
                continue

            chunks = [values[i:i+scale] for i in range(0, n - scale + 1, scale)]
            if not chunks:
                continue

            chunk_vars = [np.var(c) for c in chunks if len(c) == scale]
            if chunk_vars:
                scale_stats.append({
                    "scale": scale,
                    "mean_variance": float(np.mean(chunk_vars)),
                    "num_chunks": len(chunks),
                })

        return {
            "scales": scale_stats,
            "self_similarity": self._compute_self_similarity(values),
        }

    def _compute_self_similarity(self, values: np.ndarray) -> float:
        """Compute a simple self-similarity measure."""
        n = len(values)
        if n < 10:
            return 0.0

        # Compare first and second half statistics
        mid = n // 2
        first_half = values[:mid]
        second_half = values[mid:2*mid]

        mean_diff = abs(np.mean(first_half) - np.mean(second_half))
        std_combined = (np.std(first_half) + np.std(second_half)) / 2

        if std_combined == 0:
            return 1.0

        # Higher similarity = lower normalized difference
        similarity = 1 / (1 + mean_diff / std_combined)
        return float(similarity)

    def clustering(
        self,
        df: pd.DataFrame,
        n_clusters: int = 5,
        method: str = "kmeans",
    ) -> Dict[str, Any]:
        """
        Perform clustering on numeric columns.

        Args:
            df: DataFrame
            n_clusters: Number of clusters
            method: 'kmeans' or 'dbscan'

        Returns:
            Clustering results
        """
        try:
            from sklearn.cluster import KMeans, DBSCAN
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return {"error": "scikit-learn required for clustering"}

        # Select numeric columns
        numeric_df = df.select_dtypes(include=[np.number]).dropna()

        if len(numeric_df) < n_clusters or len(numeric_df.columns) < 1:
            return {"error": "Not enough data for clustering"}

        # Standardize
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df)

        if method == "kmeans":
            clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = clusterer.fit_predict(scaled_data)

            # Compute cluster statistics
            cluster_stats = {}
            for i in range(n_clusters):
                mask = labels == i
                cluster_data = numeric_df[mask]
                cluster_stats[f"cluster_{i}"] = {
                    "size": int(mask.sum()),
                    "percentage": float(mask.sum() / len(labels) * 100),
                    "center": {
                        col: float(cluster_data[col].mean())
                        for col in numeric_df.columns
                    },
                }

            return {
                "method": "kmeans",
                "n_clusters": n_clusters,
                "labels": labels.tolist(),
                "cluster_stats": cluster_stats,
                "inertia": float(clusterer.inertia_),
            }

        elif method == "dbscan":
            clusterer = DBSCAN(eps=0.5, min_samples=5)
            labels = clusterer.fit_predict(scaled_data)

            n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = int((labels == -1).sum())

            return {
                "method": "dbscan",
                "n_clusters_found": n_clusters_found,
                "n_noise_points": n_noise,
                "labels": labels.tolist(),
            }

        return {"error": f"Unknown method: {method}"}

    def find_relationships(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Find relationships between columns.

        Args:
            df: DataFrame
            target_column: Optional target column to analyze relationships with

        Returns:
            Relationship analysis results
        """
        results = {
            "numeric_relationships": [],
            "categorical_relationships": [],
        }

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Numeric correlations
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i+1:]:
                    corr = df[col1].corr(df[col2])
                    if abs(corr) > 0.3:
                        results["numeric_relationships"].append({
                            "columns": [col1, col2],
                            "correlation": float(corr),
                            "strength": "strong" if abs(corr) > 0.7 else "moderate",
                        })

        # Categorical associations
        if len(cat_cols) >= 2:
            for i, col1 in enumerate(cat_cols):
                for col2 in cat_cols[i+1:]:
                    # Compute Cramer's V
                    cramers_v = self._cramers_v(df[col1], df[col2])
                    if cramers_v > 0.3:
                        results["categorical_relationships"].append({
                            "columns": [col1, col2],
                            "cramers_v": float(cramers_v),
                            "strength": "strong" if cramers_v > 0.5 else "moderate",
                        })

        return results

    def _cramers_v(self, x: pd.Series, y: pd.Series) -> float:
        """Compute Cramer's V for two categorical variables."""
        try:
            from scipy.stats import chi2_contingency
        except ImportError:
            return 0.0

        confusion_matrix = pd.crosstab(x, y)
        chi2, _, _, _ = chi2_contingency(confusion_matrix)
        n = len(x)
        min_dim = min(confusion_matrix.shape) - 1

        if min_dim == 0 or n == 0:
            return 0.0

        return float(np.sqrt(chi2 / (n * min_dim)))

    def motif_detection(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect motifs/patterns using kgirl's motif engine.

        Args:
            df: DataFrame to analyze

        Returns:
            Detected motifs
        """
        results = {}

        for col in df.columns:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            if self._motif_engine:
                # Use kgirl's motif detection
                text = series.astype(str).str.cat(sep=" ")
                tags = self._motif_engine.detect_tags(text)
                results[col] = {"tags": tags}
            else:
                # Fallback: simple pattern detection
                results[col] = self._simple_motif_detection(series)

        return results

    def _simple_motif_detection(self, series: pd.Series) -> Dict[str, Any]:
        """Simple motif detection fallback."""
        tags = []

        # Check for common patterns in string data
        if str(series.dtype) in ("object", "str"):
            sample = series.head(100).astype(str).str.cat(sep=" ").upper()

            # SQL-like patterns
            if any(kw in sample for kw in ["SELECT", "WHERE", "GROUP", "ORDER"]):
                tags.append("QUERY")

            # Mathematical patterns
            if any(kw in sample for kw in ["SUM(", "MEAN(", "AVG(", "COUNT("]):
                tags.append("AGGREGATE")

            # Date patterns
            if any(kw in sample for kw in ["DATE", "TIME", "YEAR", "MONTH"]):
                tags.append("TEMPORAL")

        return {"tags": tags}


def discover_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Convenience function to discover patterns in a DataFrame.

    Args:
        df: DataFrame to analyze

    Returns:
        Pattern discovery results
    """
    engine = PatternEngine()

    return {
        "entropy": engine.entropy_analysis(df),
        "relationships": engine.find_relationships(df),
        "motifs": engine.motif_detection(df),
    }
