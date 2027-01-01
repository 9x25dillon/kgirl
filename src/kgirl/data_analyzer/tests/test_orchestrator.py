"""
Tests for orchestrator module.
"""

import asyncio
import pytest
import pandas as pd
import numpy as np

from kgirl.data_analyzer.orchestrator.pipeline import AnalysisResultTransformer
from kgirl.data_analyzer.orchestrator.adapter import DataAnalyzerOrchestrator
from kgirl.data_analyzer.models.schemas import (
    StatisticsResult,
    CorrelationResult,
    AnomalyResult,
    InsightInfo,
)


class TestAnalysisResultTransformer:
    """Tests for pipeline transformers."""

    def test_insights_to_embedding_text(self):
        insights = [
            InsightInfo(
                insight_type="quality",
                title="Missing Values",
                description="Column X has 10% missing values",
                severity="warning",
                confidence=0.9,
            ),
            InsightInfo(
                insight_type="anomaly",
                title="Outliers Found",
                description="3 outliers in column Y",
                severity="critical",
            ),
        ]
        texts = AnalysisResultTransformer.insights_to_embedding_text(insights)
        assert len(texts) == 2
        assert "Missing Values" in texts[0]
        assert "WARNING" in texts[0]
        assert "CRITICAL" in texts[1]

    def test_correlations_to_graph_edges(self):
        correlations = [
            CorrelationResult(column1="x", column2="y", pearson=0.85, spearman=0.82, p_value=0.001),
            CorrelationResult(column1="x", column2="z", pearson=-0.72, spearman=-0.70, p_value=0.01),
            CorrelationResult(column1="y", column2="w", pearson=0.1, spearman=0.12, p_value=0.5),
        ]
        edges = AnalysisResultTransformer.correlations_to_graph_edges(correlations, min_strength=0.3)
        assert len(edges) == 2
        assert edges[0]["source"] == "column:x"
        assert edges[0]["target"] == "column:y"
        assert edges[0]["weight"] == 0.85
        assert edges[0]["metadata"]["direction"] == "positive"
        assert edges[1]["metadata"]["direction"] == "negative"

    def test_correlations_to_graph_edges_min_strength(self):
        correlations = [
            CorrelationResult(column1="a", column2="b", pearson=0.2),
        ]
        edges = AnalysisResultTransformer.correlations_to_graph_edges(correlations, min_strength=0.5)
        assert len(edges) == 0

    def test_anomalies_to_graph_nodes(self):
        anomalies = [
            AnomalyResult(row_index=0, column="val", value=200, score=10.0, method="zscore", threshold=3.0),
            AnomalyResult(row_index=5, column="val", value=300, score=20.0, method="zscore", threshold=3.0),
        ]
        nodes = AnalysisResultTransformer.anomalies_to_graph_nodes(anomalies, dataset_name="test")
        assert len(nodes) == 2
        assert nodes[0]["type"] == "anomaly"
        assert nodes[0]["properties"]["dataset"] == "test"
        assert nodes[0]["properties"]["value"] == 200

    def test_anomalies_deduplication(self):
        anomalies = [
            AnomalyResult(row_index=0, column="val", value=200, score=10.0, method="zscore", threshold=3.0),
            AnomalyResult(row_index=0, column="val", value=200, score=10.0, method="zscore", threshold=3.0),
        ]
        nodes = AnalysisResultTransformer.anomalies_to_graph_nodes(anomalies)
        assert len(nodes) == 1

    def test_statistics_to_embedding_text(self):
        stats = [
            StatisticsResult(
                column="price", count=1000, null_count=5, unique_count=800, dtype="float64",
                mean=99.5, std=15.2, min=10.0, max=250.0, median=95.0,
                skewness=1.2, kurtosis=3.5,
            ),
        ]
        texts = AnalysisResultTransformer.statistics_to_embedding_text(stats)
        assert len(texts) == 1
        assert "price" in texts[0]
        assert "1000 values" in texts[0]
        assert "mean=" in texts[0]

    def test_analysis_to_cognitive_context(self):
        stats = [
            StatisticsResult(column="x", count=100, null_count=0, unique_count=100, dtype="float64", mean=50.0, std=10.0, min=0.0, max=100.0, median=50.0),
        ]
        insights = [
            InsightInfo(insight_type="quality", title="Test", description="Desc", severity="warning"),
        ]
        context = AnalysisResultTransformer.analysis_to_cognitive_context(
            stats=stats, insights=insights, dataset_name="mydata"
        )
        assert context["source"] == "data_analyzer"
        assert context["dataset"] == "mydata"
        assert "statistics" in context["components"]
        assert "insights" in context["components"]
        assert context["components"]["insights"]["total"] == 1

    def test_analysis_to_cognitive_context_empty(self):
        context = AnalysisResultTransformer.analysis_to_cognitive_context()
        assert context["components"] == {}


class TestDataAnalyzerOrchestrator:
    """Tests for the orchestrator adapter."""

    def test_init(self):
        orch = DataAnalyzerOrchestrator()
        assert orch.metrics.total_flows == 0

    def test_get_status(self):
        orch = DataAnalyzerOrchestrator()
        status = orch.get_status()
        assert status["status"] == "active"
        assert status["datasets_analyzed"] == 0

    def test_get_metrics(self):
        orch = DataAnalyzerOrchestrator()
        metrics = orch.get_metrics()
        assert metrics["total_flows"] == 0
        assert metrics["successful_flows"] == 0

    @pytest.mark.asyncio
    async def test_flow_analyze_dataset(self, sample_numeric_df):
        orch = DataAnalyzerOrchestrator()
        results = await orch.flow_analyze_dataset(sample_numeric_df, dataset_name="test")
        assert "statistics" in results
        assert "correlations" in results
        assert "anomalies" in results
        assert "insights" in results
        assert orch.metrics.datasets_analyzed == 1
        assert orch.metrics.successful_flows == 1

    @pytest.mark.asyncio
    async def test_flow_analysis_to_embeddings(self, sample_numeric_df):
        orch = DataAnalyzerOrchestrator()
        await orch.flow_analyze_dataset(sample_numeric_df, dataset_name="test")
        texts = await orch.flow_analysis_to_embeddings(dataset_name="test")
        assert isinstance(texts, list)
        assert len(texts) > 0
        assert all(isinstance(t, str) for t in texts)

    @pytest.mark.asyncio
    async def test_flow_analysis_to_embeddings_no_results(self):
        orch = DataAnalyzerOrchestrator()
        with pytest.raises(ValueError, match="No analysis results"):
            await orch.flow_analysis_to_embeddings(dataset_name="nonexistent")

    @pytest.mark.asyncio
    async def test_flow_analysis_to_knowledge_graph(self, sample_correlated_df):
        orch = DataAnalyzerOrchestrator()
        await orch.flow_analyze_dataset(sample_correlated_df, dataset_name="corr_test")
        graph = await orch.flow_analysis_to_knowledge_graph(dataset_name="corr_test")
        assert "nodes" in graph
        assert "edges" in graph
        assert isinstance(graph["edges"], list)

    @pytest.mark.asyncio
    async def test_metrics_tracking(self, sample_numeric_df):
        orch = DataAnalyzerOrchestrator()
        await orch.flow_analyze_dataset(sample_numeric_df, dataset_name="test")
        await orch.flow_analysis_to_embeddings(dataset_name="test")

        metrics = orch.get_metrics()
        assert metrics["total_flows"] == 2
        assert metrics["successful_flows"] == 2
        assert metrics["avg_flow_time"] > 0
        assert "analyze_dataset" in metrics["flows_by_type"]
        assert "analysis_to_embeddings" in metrics["flows_by_type"]
