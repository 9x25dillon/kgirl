"""
Tests for LLM components.
"""

import pytest

from kgirl.data_analyzer.llm import RuleBasedFallback, parse_query
from kgirl.data_analyzer.llm.query_parser import QueryExecutor
from kgirl.data_analyzer.llm.narrator import ResultNarrator


class TestRuleBasedFallback:
    """Tests for rule-based query parsing."""

    def test_parse_summary_intent(self):
        """Test parsing summary queries."""
        fallback = RuleBasedFallback()

        assert fallback.parse_intent("give me a summary") == "summary"
        assert fallback.parse_intent("describe the data") == "summary"
        assert fallback.parse_intent("what is this dataset about") == "summary"

    def test_parse_correlation_intent(self):
        """Test parsing correlation queries."""
        fallback = RuleBasedFallback()

        assert fallback.parse_intent("show correlations") == "correlation"
        assert fallback.parse_intent("what columns are related") == "correlation"
        assert fallback.parse_intent("find relationships") == "correlation"

    def test_parse_anomaly_intent(self):
        """Test parsing anomaly queries."""
        fallback = RuleBasedFallback()

        assert fallback.parse_intent("find outliers") == "anomaly"
        assert fallback.parse_intent("show anomalies") == "anomaly"
        assert fallback.parse_intent("what values are unusual") == "anomaly"

    def test_parse_trend_intent(self):
        """Test parsing trend queries."""
        fallback = RuleBasedFallback()

        assert fallback.parse_intent("show trends over time") == "trend"
        assert fallback.parse_intent("how has value changed") == "trend"
        assert fallback.parse_intent("is there growth") == "trend"

    def test_extract_columns(self):
        """Test extracting column references."""
        fallback = RuleBasedFallback()
        columns = ["revenue", "cost", "profit", "date"]

        extracted = fallback.extract_columns("show revenue and cost", columns)
        assert "revenue" in extracted
        assert "cost" in extracted

    def test_parse_query_structure(self):
        """Test complete query parsing."""
        fallback = RuleBasedFallback()
        columns = ["revenue", "cost", "profit"]

        result = fallback.parse_query(
            "show top 10 revenue correlations",
            columns
        )

        assert result["intent"] == "correlation"
        assert result["limit"] == 10
        assert "revenue" in result["columns"]


class TestNLQueryParser:
    """Tests for natural language query parsing."""

    def test_parse_with_rules(self, sample_numeric_df):
        """Test parsing with rule-based fallback."""
        columns = sample_numeric_df.columns.tolist()

        parsed = parse_query(
            "show correlations between value_a and value_b",
            columns,
            use_llm=False  # Force rules
        )

        assert parsed.intent == "correlation"
        assert parsed.confidence < 1.0  # Rule-based has lower confidence

    def test_parse_returns_parsed_query(self, sample_numeric_df):
        """Test that parse returns ParsedQuery object."""
        columns = sample_numeric_df.columns.tolist()

        parsed = parse_query("summarize", columns, use_llm=False)

        assert hasattr(parsed, "original_query")
        assert hasattr(parsed, "intent")
        assert hasattr(parsed, "columns")
        assert hasattr(parsed, "confidence")


class TestQueryExecutor:
    """Tests for query execution."""

    def test_execute_summary(self, sample_numeric_df):
        """Test executing summary query."""
        from kgirl.data_analyzer.models.schemas import ParsedQuery

        executor = QueryExecutor()
        parsed = ParsedQuery(
            original_query="summary",
            intent="summary",
            columns=[],
        )

        result = executor.execute(parsed, sample_numeric_df)

        assert result["type"] == "summary"
        assert "results" in result

    def test_execute_statistics(self, sample_numeric_df):
        """Test executing statistics query."""
        from kgirl.data_analyzer.models.schemas import ParsedQuery

        executor = QueryExecutor()
        parsed = ParsedQuery(
            original_query="stats",
            intent="statistics",
            columns=["value_a"],
        )

        result = executor.execute(parsed, sample_numeric_df)

        assert result["type"] == "statistics"
        assert len(result["results"]) > 0

    def test_execute_correlation(self, sample_correlated_df):
        """Test executing correlation query."""
        from kgirl.data_analyzer.models.schemas import ParsedQuery

        executor = QueryExecutor()
        parsed = ParsedQuery(
            original_query="correlations",
            intent="correlation",
            columns=[],
        )

        result = executor.execute(parsed, sample_correlated_df)

        assert result["type"] == "correlation"
        assert len(result["results"]) > 0

    def test_execute_anomaly(self, sample_with_outliers_df):
        """Test executing anomaly query."""
        from kgirl.data_analyzer.models.schemas import ParsedQuery

        executor = QueryExecutor()
        parsed = ParsedQuery(
            original_query="find outliers",
            intent="anomaly",
            columns=[],
        )

        result = executor.execute(parsed, sample_with_outliers_df)

        assert result["type"] == "anomaly"
        assert "anomalies" in result["results"]


class TestResultNarrator:
    """Tests for result narration."""

    def test_narrate_summary(self):
        """Test narrating summary results."""
        narrator = ResultNarrator()

        results = {
            "results": {
                "row_count": 100,
                "column_count": 5,
                "memory_usage_bytes": 8000,
                "missing_values": 10,
                "missing_ratio": 0.02,
                "duplicate_rows": 0,
            }
        }

        narrative = narrator.narrate(results, "summary", use_llm=False)

        assert "100" in narrative
        assert "5" in narrative

    def test_narrate_correlation(self):
        """Test narrating correlation results."""
        narrator = ResultNarrator()

        results = {
            "results": [
                {
                    "column1": "x",
                    "column2": "y",
                    "pearson": 0.95,
                    "p_value": 0.001,
                }
            ]
        }

        narrative = narrator.narrate(results, "correlation", use_llm=False)

        assert "x" in narrative
        assert "y" in narrative
        assert "strong" in narrative.lower()

    def test_narrate_anomaly(self):
        """Test narrating anomaly results."""
        narrator = ResultNarrator()

        results = {
            "results": {
                "summary": {
                    "total_anomalies": 5,
                    "affected_rows": 5,
                    "affected_rows_ratio": 0.05,
                    "by_column": {"value": {"count": 5}},
                }
            }
        }

        narrative = narrator.narrate(results, "anomaly", use_llm=False)

        assert "5" in narrative
        assert "anomal" in narrative.lower()

    def test_narrate_error(self):
        """Test narrating error results."""
        narrator = ResultNarrator()

        results = {"message": "Something went wrong"}

        narrative = narrator.narrate(results, "error", use_llm=False)

        assert "error" in narrative.lower()
        assert "Something went wrong" in narrative
