"""
Result narrator - converts analysis results to natural language.
"""

import logging
from typing import Dict, Any, List, Optional

from .transformer_backend import TransformerLLM, get_llm

logger = logging.getLogger(__name__)


class ResultNarrator:
    """Converts analysis results into human-readable narratives."""

    SYSTEM_PROMPT = """You are a data analyst assistant. Given analysis results in JSON format, provide a clear, concise natural language summary.

Guidelines:
- Be specific about numbers and findings
- Highlight the most important insights
- Use plain language, avoid jargon
- Keep responses focused and brief
- If results show issues, mention them clearly"""

    def __init__(self, llm: Optional[TransformerLLM] = None):
        """
        Initialize the narrator.

        Args:
            llm: LLM instance for generating narratives
        """
        self.llm = llm

    def narrate(
        self,
        results: Dict[str, Any],
        result_type: str,
        use_llm: bool = True,
    ) -> str:
        """
        Generate a narrative for analysis results.

        Args:
            results: Analysis results dictionary
            result_type: Type of analysis (summary, correlation, etc.)
            use_llm: Whether to use LLM for narration

        Returns:
            Human-readable narrative
        """
        # Try LLM first if requested
        if use_llm:
            llm = self.llm or get_llm(use_fallback=False)

            if isinstance(llm, TransformerLLM) and llm.is_available():
                try:
                    return self._narrate_with_llm(results, result_type, llm)
                except Exception as e:
                    logger.warning(f"LLM narration failed, using templates: {e}")

        # Fall back to template-based narration
        return self._narrate_with_templates(results, result_type)

    def _narrate_with_llm(
        self,
        results: Dict[str, Any],
        result_type: str,
        llm: TransformerLLM,
    ) -> str:
        """Generate narrative using LLM."""
        import json

        prompt = f"""Analysis Type: {result_type}
Results:
{json.dumps(results, indent=2, default=str)[:2000]}

Provide a brief natural language summary of these analysis results."""

        return llm.generate(
            prompt,
            system_prompt=self.SYSTEM_PROMPT,
            max_tokens=300,
            temperature=0.3,
        )

    def _narrate_with_templates(
        self,
        results: Dict[str, Any],
        result_type: str,
    ) -> str:
        """Generate narrative using templates."""
        narrators = {
            "summary": self._narrate_summary,
            "statistics": self._narrate_statistics,
            "correlation": self._narrate_correlation,
            "distribution": self._narrate_distribution,
            "anomaly": self._narrate_anomaly,
            "trend": self._narrate_trend,
            "compare": self._narrate_compare,
            "missing": self._narrate_missing,
            "error": self._narrate_error,
        }

        narrator = narrators.get(result_type, self._narrate_generic)
        return narrator(results)

    def _narrate_summary(self, results: Dict[str, Any]) -> str:
        """Narrate summary results."""
        r = results.get("results", results)

        lines = [
            f"Dataset Overview:",
            f"- {r.get('row_count', 'N/A')} rows and {r.get('column_count', 'N/A')} columns",
            f"- Memory usage: {self._format_bytes(r.get('memory_usage_bytes', 0))}",
        ]

        if r.get("missing_values", 0) > 0:
            lines.append(f"- Missing values: {r['missing_values']} ({r.get('missing_ratio', 0)*100:.1f}%)")

        if r.get("duplicate_rows", 0) > 0:
            lines.append(f"- Duplicate rows: {r['duplicate_rows']}")

        cols = r.get("columns", {})
        if cols:
            lines.append(f"- Numeric columns: {len(cols.get('numeric', []))}")
            lines.append(f"- Categorical columns: {len(cols.get('categorical', []))}")

        return "\n".join(lines)

    def _narrate_statistics(self, results: Dict[str, Any]) -> str:
        """Narrate statistics results."""
        stats_list = results.get("results", results)
        if not stats_list:
            return "No statistics available."

        lines = ["Statistical Summary:"]

        for stat in stats_list[:5]:  # Limit to 5 columns
            col = stat.get("column", "Unknown")
            lines.append(f"\n{col}:")

            if stat.get("mean") is not None:
                lines.append(f"  Mean: {stat['mean']:.2f}, Std: {stat.get('std', 0):.2f}")
                lines.append(f"  Range: [{stat.get('min', 'N/A'):.2f}, {stat.get('max', 'N/A'):.2f}]")
            elif stat.get("mode") is not None:
                lines.append(f"  Mode: {stat['mode']}")
                lines.append(f"  Unique values: {stat.get('unique_count', 'N/A')}")

            if stat.get("null_count", 0) > 0:
                lines.append(f"  Missing: {stat['null_count']} values")

        return "\n".join(lines)

    def _narrate_correlation(self, results: Dict[str, Any]) -> str:
        """Narrate correlation results."""
        corrs = results.get("results", results)
        if not corrs:
            return "No significant correlations found."

        lines = ["Correlation Analysis:"]

        for corr in corrs[:10]:  # Top 10
            col1 = corr.get("column1", "?")
            col2 = corr.get("column2", "?")
            r = corr.get("pearson", 0)
            p = corr.get("p_value", 1)

            strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.5 else "weak"
            direction = "positive" if r > 0 else "negative"
            sig = "significant" if p < 0.05 else "not significant"

            lines.append(f"- {col1} vs {col2}: {r:.3f} ({strength} {direction}, {sig})")

        return "\n".join(lines)

    def _narrate_distribution(self, results: Dict[str, Any]) -> str:
        """Narrate distribution results."""
        dists = results.get("results", results)
        if not dists:
            return "No distribution data available."

        lines = ["Distribution Analysis:"]

        for dist in dists:
            col = dist.get("column", "Unknown")
            lines.append(f"\n{col}:")

            if dist.get("type") == "categorical":
                counts = dist.get("value_counts", {})
                top_3 = list(counts.items())[:3]
                lines.append(f"  Top values: {', '.join(f'{k}: {v}' for k, v in top_3)}")
            else:
                norm_test = dist.get("normality_test", {})
                is_normal = norm_test.get("is_normal", False)
                lines.append(f"  Normal distribution: {'Yes' if is_normal else 'No'}")

                best_fit = dist.get("best_fit", {})
                if best_fit:
                    lines.append(f"  Best fit: {best_fit.get('distribution', 'unknown')}")

        return "\n".join(lines)

    def _narrate_anomaly(self, results: Dict[str, Any]) -> str:
        """Narrate anomaly detection results."""
        r = results.get("results", results)
        summary = r.get("summary", r)

        total = summary.get("total_anomalies", 0)
        affected = summary.get("affected_rows", 0)
        ratio = summary.get("affected_rows_ratio", 0)

        if total == 0:
            return "No anomalies detected in the dataset."

        lines = [
            f"Anomaly Detection Results:",
            f"- Total anomalies found: {total}",
            f"- Affected rows: {affected} ({ratio*100:.1f}%)",
        ]

        by_column = summary.get("by_column", {})
        if by_column:
            lines.append("- By column:")
            for col, info in list(by_column.items())[:5]:
                lines.append(f"  - {col}: {info.get('count', 0)} anomalies")

        return "\n".join(lines)

    def _narrate_trend(self, results: Dict[str, Any]) -> str:
        """Narrate trend analysis results."""
        r = results.get("results", results)

        trend = r.get("trend", {})
        direction = trend.get("direction", "unknown")
        r_squared = trend.get("r_squared", 0)

        growth = r.get("growth", {})
        total_growth = growth.get("total", 0)

        lines = [
            f"Trend Analysis:",
            f"- Overall trend: {direction}",
            f"- R-squared: {r_squared:.3f}",
            f"- Total change: {total_growth*100:.1f}%",
        ]

        change_points = r.get("change_points", [])
        if change_points:
            lines.append(f"- {len(change_points)} significant change points detected")

        return "\n".join(lines)

    def _narrate_compare(self, results: Dict[str, Any]) -> str:
        """Narrate comparison results."""
        stats = results.get("results", results)
        if not stats:
            return "No comparison data available."

        lines = ["Comparison:"]
        for stat in stats:
            col = stat.get("column", "Unknown")
            mean = stat.get("mean")
            if mean is not None:
                lines.append(f"- {col}: mean={mean:.2f}, std={stat.get('std', 0):.2f}")
            else:
                lines.append(f"- {col}: {stat.get('unique_count', 'N/A')} unique values")

        return "\n".join(lines)

    def _narrate_missing(self, results: Dict[str, Any]) -> str:
        """Narrate missing value analysis."""
        r = results.get("results", results)

        total = r.get("total", 0)
        pct = r.get("percentage", 0)

        if total == 0:
            return "No missing values in the dataset."

        lines = [
            f"Missing Value Analysis:",
            f"- Total missing: {total} ({pct:.1f}%)",
        ]

        by_column = r.get("by_column", {})
        non_zero = {k: v for k, v in by_column.items() if v > 0}

        if non_zero:
            lines.append("- Columns with missing values:")
            for col, count in sorted(non_zero.items(), key=lambda x: -x[1])[:10]:
                lines.append(f"  - {col}: {count}")

        return "\n".join(lines)

    def _narrate_error(self, results: Dict[str, Any]) -> str:
        """Narrate error results."""
        message = results.get("message", "An error occurred")
        return f"Error: {message}"

    def _narrate_generic(self, results: Dict[str, Any]) -> str:
        """Generic narration for unknown result types."""
        import json
        return f"Analysis Results:\n{json.dumps(results, indent=2, default=str)[:500]}"

    def _format_bytes(self, bytes_value: int) -> str:
        """Format bytes to human readable."""
        for unit in ["B", "KB", "MB", "GB"]:
            if abs(bytes_value) < 1024:
                return f"{bytes_value:.1f} {unit}"
            bytes_value /= 1024
        return f"{bytes_value:.1f} TB"


def narrate_results(
    results: Dict[str, Any],
    result_type: str,
    use_llm: bool = True,
) -> str:
    """
    Convenience function to narrate results.

    Args:
        results: Analysis results
        result_type: Type of analysis
        use_llm: Whether to use LLM

    Returns:
        Narrative string
    """
    narrator = ResultNarrator()
    return narrator.narrate(results, result_type, use_llm)
