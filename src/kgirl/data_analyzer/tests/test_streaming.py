"""
Tests for streaming module.
"""

import asyncio
import os
import tempfile
import time

import pytest
import pandas as pd
import numpy as np

from kgirl.data_analyzer.streaming.watcher import FileWatcher
from kgirl.data_analyzer.streaming.incremental import IncrementalAnalyzer
from kgirl.data_analyzer.streaming.html_dashboard import get_dashboard_html
from kgirl.data_analyzer.models.schemas import StreamingEvent


class TestFileWatcher:
    """Tests for file watcher."""

    @pytest.mark.asyncio
    async def test_start_stop(self, tmp_path):
        test_file = tmp_path / "test.csv"
        test_file.write_text("a,b\n1,2\n")

        watcher = FileWatcher(str(test_file), interval=0.1)
        assert not watcher.is_running
        await watcher.start()
        assert watcher.is_running
        await watcher.stop()
        assert not watcher.is_running

    @pytest.mark.asyncio
    async def test_detects_change(self, tmp_path):
        test_file = tmp_path / "test.csv"
        test_file.write_text("a,b\n1,2\n")

        changes = []

        async def on_change(path):
            changes.append(path)

        watcher = FileWatcher(str(test_file), interval=0.1, on_change=on_change)
        await watcher.start()

        # Wait for initial state capture
        await asyncio.sleep(0.2)

        # Modify file
        test_file.write_text("a,b\n1,2\n3,4\n")

        # Wait for detection
        await asyncio.sleep(0.3)

        await watcher.stop()
        assert len(changes) >= 1

    @pytest.mark.asyncio
    async def test_missing_file_no_crash(self, tmp_path):
        watcher = FileWatcher(str(tmp_path / "nonexistent.csv"), interval=0.1)
        await watcher.start()
        await asyncio.sleep(0.3)
        await watcher.stop()

    @pytest.mark.asyncio
    async def test_callback_error_doesnt_crash(self, tmp_path):
        test_file = tmp_path / "test.csv"
        test_file.write_text("a,b\n1,2\n")

        async def bad_callback(path):
            raise ValueError("test error")

        watcher = FileWatcher(str(test_file), interval=0.1, on_change=bad_callback)
        await watcher.start()
        await asyncio.sleep(0.2)
        test_file.write_text("a,b\n1,2\n3,4\n")
        await asyncio.sleep(0.3)
        await watcher.stop()
        # Should not crash


class TestIncrementalAnalyzer:
    """Tests for incremental analysis."""

    def test_first_analysis(self, sample_numeric_df):
        analyzer = IncrementalAnalyzer()
        assert not analyzer.has_previous
        results = analyzer.analyze(sample_numeric_df)
        assert results["is_first"] is True
        assert results["deltas"] is None
        assert results["analysis_number"] == 1
        assert analyzer.has_previous

    def test_incremental_with_deltas(self, sample_numeric_df):
        analyzer = IncrementalAnalyzer()

        # First analysis
        results1 = analyzer.analyze(sample_numeric_df)
        assert results1["is_first"] is True

        # Modify data slightly
        df2 = sample_numeric_df.copy()
        df2 = pd.concat([df2, pd.DataFrame({
            "id": [100, 101],
            "value_a": [200.0, 300.0],
            "value_b": [60.0, 70.0],
            "value_c": [5.0, 6.0],
            "category": ["A", "B"],
        })], ignore_index=True)

        # Second analysis
        results2 = analyzer.analyze(df2)
        assert results2["is_first"] is False
        assert results2["deltas"] is not None
        assert results2["deltas"]["row_count_change"] == 2
        assert results2["analysis_number"] == 2

    def test_analysis_count(self, sample_numeric_df):
        analyzer = IncrementalAnalyzer()
        assert analyzer.analysis_count == 0
        analyzer.analyze(sample_numeric_df)
        assert analyzer.analysis_count == 1
        analyzer.analyze(sample_numeric_df)
        assert analyzer.analysis_count == 2

    def test_current_results_structure(self, sample_numeric_df):
        analyzer = IncrementalAnalyzer()
        results = analyzer.analyze(sample_numeric_df)
        current = results["current"]
        assert "row_count" in current
        assert "column_count" in current
        assert "statistics" in current
        assert "correlations" in current
        assert "anomalies" in current
        assert "insights" in current
        assert "analysis_time" in current
        assert current["row_count"] == 100

    def test_delta_fields(self, sample_numeric_df):
        analyzer = IncrementalAnalyzer()
        analyzer.analyze(sample_numeric_df)
        results = analyzer.analyze(sample_numeric_df)  # Same data
        deltas = results["deltas"]
        assert "row_count_change" in deltas
        assert "anomaly_count_change" in deltas
        assert "new_anomaly_columns" in deltas
        assert "resolved_anomaly_columns" in deltas
        assert "insight_count_change" in deltas
        assert "correlation_count_change" in deltas
        assert "statistics" in deltas
        assert deltas["row_count_change"] == 0


class TestHtmlDashboard:
    """Tests for HTML dashboard template."""

    def test_template_exists(self):
        html = get_dashboard_html()
        assert isinstance(html, str)
        assert len(html) > 0

    def test_template_has_websocket(self):
        html = get_dashboard_html()
        assert "WebSocket" in html
        assert "/ws" in html

    def test_template_has_plotly(self):
        html = get_dashboard_html()
        assert "plotly" in html.lower()

    def test_template_has_required_elements(self):
        html = get_dashboard_html()
        assert "statusDot" in html
        assert "chart-distribution" in html
        assert "chart-correlation" in html
        assert "chart-anomalies" in html
        assert "metrics" in html


class TestStreamingEvent:
    """Tests for StreamingEvent dataclass."""

    def test_create(self):
        event = StreamingEvent(
            event_type="file_changed",
            timestamp=1234567890.0,
            data={"path": "/tmp/test.csv"},
        )
        assert event.event_type == "file_changed"

    def test_to_dict(self):
        event = StreamingEvent(
            event_type="analysis_update",
            timestamp=1000.0,
            data={"rows": 100},
        )
        d = event.to_dict()
        assert d["event_type"] == "analysis_update"
        assert d["timestamp"] == 1000.0
        assert d["data"]["rows"] == 100

    def test_defaults(self):
        event = StreamingEvent(event_type="status")
        assert event.timestamp == 0.0
        assert event.data == {}
