"""
Natural language query parser - converts user queries to analysis intents.
"""

import json
import logging
from typing import List, Dict, Any, Optional

from ..models.schemas import ParsedQuery
from .transformer_backend import TransformerLLM, RuleBasedFallback, get_llm

logger = logging.getLogger(__name__)


class NLQueryParser:
    """Parse natural language queries into structured analysis requests."""

    SYSTEM_PROMPT = """You are a data analysis assistant. Parse the user's query about a dataset and return structured JSON.

Given a query and list of available columns, determine:
1. intent: What type of analysis is requested (one of: summary, correlation, distribution, anomaly, trend, compare, statistics, filter, group)
2. columns: Which columns are relevant (use exact column names from the list)
3. filters: Any filtering conditions
4. aggregations: Any aggregation operations (sum, mean, count, etc.)
5. time_column: If temporal analysis, which column is the time dimension
6. group_by: If grouping requested, which column to group by
7. limit: If user wants top/bottom N results

Always respond with valid JSON only, no explanations."""

    def __init__(
        self,
        llm: Optional[TransformerLLM] = None,
        fallback: Optional[RuleBasedFallback] = None,
    ):
        """
        Initialize the query parser.

        Args:
            llm: LLM instance (uses global if not provided)
            fallback: Rule-based fallback (uses global if not provided)
        """
        self.llm = llm
        self.fallback = fallback or RuleBasedFallback()

    def parse(
        self,
        query: str,
        columns: List[str],
        use_llm: bool = True,
    ) -> ParsedQuery:
        """
        Parse a natural language query.

        Args:
            query: User's natural language query
            columns: Available column names
            use_llm: Whether to use LLM (falls back to rules if unavailable)

        Returns:
            ParsedQuery object
        """
        # Try LLM first if requested
        if use_llm:
            llm = self.llm or get_llm(use_fallback=False)

            if isinstance(llm, TransformerLLM) and llm.is_available():
                try:
                    return self._parse_with_llm(query, columns, llm)
                except Exception as e:
                    logger.warning(f"LLM parsing failed, using fallback: {e}")

        # Fall back to rule-based parsing
        return self._parse_with_rules(query, columns)

    def _parse_with_llm(
        self,
        query: str,
        columns: List[str],
        llm: TransformerLLM,
    ) -> ParsedQuery:
        """Parse using LLM."""
        prompt = f"""Query: "{query}"
Available columns: {columns}

Return JSON with these fields:
- intent: string (summary|correlation|distribution|anomaly|trend|compare|statistics|filter|group)
- columns: list of column names
- filters: object with conditions
- aggregations: list of operations
- time_column: string or null
- group_by: string or null
- limit: number or null"""

        response = llm.generate(
            prompt,
            system_prompt=self.SYSTEM_PROMPT,
            max_tokens=256,
            temperature=0.1,  # Low temperature for structured output
        )

        # Parse JSON response
        parsed = self._extract_json(response)

        return ParsedQuery(
            original_query=query,
            intent=parsed.get("intent", "summary"),
            columns=parsed.get("columns", []),
            filters=parsed.get("filters", {}),
            aggregations=parsed.get("aggregations", []),
            time_column=parsed.get("time_column"),
            group_by=parsed.get("group_by"),
            limit=parsed.get("limit"),
            confidence=0.9,
        )

    def _parse_with_rules(
        self,
        query: str,
        columns: List[str],
    ) -> ParsedQuery:
        """Parse using rule-based fallback."""
        parsed = self.fallback.parse_query(query, columns)

        return ParsedQuery(
            original_query=query,
            intent=parsed["intent"],
            columns=parsed.get("columns", []),
            filters={},
            aggregations=[],
            time_column=None,
            group_by=None,
            limit=parsed.get("limit"),
            confidence=parsed.get("confidence", 0.7),
        )

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extract JSON from LLM response."""
        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON block
        import re

        # Look for ```json ... ```
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Look for any {...} block
        json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        # Return empty dict as fallback
        return {}


def parse_query(
    query: str,
    columns: List[str],
    use_llm: bool = True,
) -> ParsedQuery:
    """
    Convenience function to parse a query.

    Args:
        query: Natural language query
        columns: Available column names
        use_llm: Whether to try LLM first

    Returns:
        ParsedQuery object
    """
    parser = NLQueryParser()
    return parser.parse(query, columns, use_llm)


class QueryExecutor:
    """Execute parsed queries against DataFrames."""

    def __init__(self):
        """Initialize query executor."""
        from ..analysis import (
            StatisticalEngine,
            CorrelationEngine,
            AnomalyDetector,
            TimeSeriesAnalyzer,
            PatternEngine,
        )

        self.stats_engine = StatisticalEngine()
        self.corr_engine = CorrelationEngine()
        self.anomaly_detector = AnomalyDetector()
        self.ts_analyzer = TimeSeriesAnalyzer()
        self.pattern_engine = PatternEngine()

    def execute(
        self,
        parsed: ParsedQuery,
        df: "pd.DataFrame",
    ) -> Dict[str, Any]:
        """
        Execute a parsed query against a DataFrame.

        Args:
            parsed: Parsed query
            df: DataFrame to query

        Returns:
            Query results
        """
        import pandas as pd

        intent = parsed.intent
        columns = parsed.columns if parsed.columns else None

        if intent == "summary":
            return {
                "type": "summary",
                "results": self.stats_engine.summary_statistics(df),
            }

        elif intent == "statistics" or intent == "stats":
            stats = self.stats_engine.descriptive_stats(df, columns)
            return {
                "type": "statistics",
                "results": [s.to_dict() for s in stats],
            }

        elif intent == "correlation":
            if len(parsed.columns) == 2:
                # Specific pair
                results = self.corr_engine.pairwise_correlations(df, parsed.columns)
            else:
                # All correlations above threshold
                results = self.corr_engine.find_strong_correlations(df, threshold=0.5)
            return {
                "type": "correlation",
                "results": [r.to_dict() for r in results],
            }

        elif intent == "distribution":
            if not parsed.columns:
                # Pick first numeric column
                numeric_cols = df.select_dtypes(include=["number"]).columns
                if len(numeric_cols) > 0:
                    parsed.columns = [numeric_cols[0]]

            results = []
            for col in parsed.columns:
                dist = self.stats_engine.distribution_analysis(df, col)
                results.append(dist)

            return {
                "type": "distribution",
                "results": results,
            }

        elif intent == "anomaly":
            anomalies = self.anomaly_detector.detect(df, columns=columns)
            summary = self.anomaly_detector.summary(anomalies, df)
            return {
                "type": "anomaly",
                "results": {
                    "anomalies": [a.to_dict() for a in anomalies[:100]],  # Limit
                    "summary": summary,
                },
            }

        elif intent == "trend":
            if parsed.time_column:
                time_col = parsed.time_column
            else:
                # Try to find a time column
                from ..ingestion.schema_detector import infer_time_column
                time_col = infer_time_column(df)

            if not time_col:
                return {
                    "type": "error",
                    "message": "No time column found for trend analysis",
                }

            value_col = parsed.columns[0] if parsed.columns else df.select_dtypes(include=["number"]).columns[0]

            return {
                "type": "trend",
                "results": self.ts_analyzer.analyze_trends(df, time_col, value_col),
            }

        elif intent == "compare":
            if len(parsed.columns) >= 2:
                results = []
                for col in parsed.columns:
                    stats = self.stats_engine.descriptive_stats(df, [col])
                    results.extend([s.to_dict() for s in stats])
                return {
                    "type": "compare",
                    "results": results,
                }
            return {
                "type": "error",
                "message": "Need at least 2 columns to compare",
            }

        elif intent == "group":
            if not parsed.group_by:
                return {
                    "type": "error",
                    "message": "No grouping column specified",
                }

            grouped = df.groupby(parsed.group_by).agg(["mean", "count", "sum"])
            return {
                "type": "group",
                "results": grouped.to_dict(),
            }

        elif intent == "filter":
            # Simple filter based on parsed conditions
            return {
                "type": "filter",
                "message": "Filter execution not fully implemented",
                "filters": parsed.filters,
            }

        elif intent == "top" or intent == "bottom":
            if not parsed.columns:
                return {"type": "error", "message": "No column specified for ranking"}

            col = parsed.columns[0]
            limit = parsed.limit or 10
            ascending = intent == "bottom"

            result = df.nlargest(limit, col) if not ascending else df.nsmallest(limit, col)
            return {
                "type": intent,
                "results": result.to_dict(orient="records"),
            }

        elif intent == "count":
            if parsed.columns:
                counts = {col: df[col].value_counts().to_dict() for col in parsed.columns}
            else:
                counts = {"total_rows": len(df)}
            return {
                "type": "count",
                "results": counts,
            }

        elif intent == "missing":
            missing = df.isna().sum().to_dict()
            return {
                "type": "missing",
                "results": {
                    "by_column": missing,
                    "total": sum(missing.values()),
                    "percentage": sum(missing.values()) / (len(df) * len(df.columns)) * 100,
                },
            }

        else:
            # Default to summary
            return {
                "type": "summary",
                "results": self.stats_engine.summary_statistics(df),
            }
