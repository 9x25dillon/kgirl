"""
FastAPI + WebSocket server for live analysis dashboard.

Factory function pattern: create_analyzer_app() returns a FastAPI instance.
No global state - everything is scoped to the app.
"""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..ingestion import load_data
from ..models.schemas import AnomalyResult
from .watcher import FileWatcher
from .incremental import IncrementalAnalyzer
from .html_dashboard import get_dashboard_html

logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

try:
    from ..visualization.interactive import InteractiveChartEngine, PLOTLY_AVAILABLE
except ImportError:
    PLOTLY_AVAILABLE = False


class ConnectionManager:
    """Manage WebSocket connections for real-time dashboard updates."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        for conn in disconnected:
            self.disconnect(conn)


def _serialize_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Make analysis results JSON-serializable."""
    serialized = {
        "analysis_number": results.get("analysis_number", 0),
        "is_first": results.get("is_first", True),
        "deltas": results.get("deltas"),
    }

    current = results.get("current", {})
    serialized["current"] = {
        "timestamp": current.get("timestamp", 0),
        "row_count": current.get("row_count", 0),
        "column_count": current.get("column_count", 0),
        "analysis_time": current.get("analysis_time", 0),
        "anomalies": [
            a.to_dict() if hasattr(a, "to_dict") else a
            for a in (current.get("anomalies") or [])[:20]
        ],
        "insights": [
            i.to_dict() if hasattr(i, "to_dict") else i
            for i in (current.get("insights") or [])
        ],
        "correlations": [
            c.to_dict() if hasattr(c, "to_dict") else c
            for c in (current.get("correlations") or [])[:20]
        ],
        "statistics": [
            s.to_dict() if hasattr(s, "to_dict") else s
            for s in (current.get("statistics") or [])
        ],
    }

    return serialized


def create_analyzer_app(
    file_path: str,
    file_type: Optional[str] = None,
    watch: bool = True,
    watch_interval: float = 2.0,
) -> "FastAPI":
    """Create a FastAPI app for the live analysis dashboard.

    Args:
        file_path: Path to the data file.
        file_type: File type (auto-detected if None).
        watch: Whether to watch the file for changes.
        watch_interval: File polling interval in seconds.

    Returns:
        FastAPI application instance.
    """
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI is required. Install with: pip install fastapi uvicorn")

    app = FastAPI(title="kgirl Data Analyzer Dashboard")
    manager = ConnectionManager()
    analyzer = IncrementalAnalyzer()
    chart_engine = InteractiveChartEngine() if PLOTLY_AVAILABLE else None

    # State
    state: Dict[str, Any] = {
        "file_path": file_path,
        "file_type": file_type,
        "latest_results": None,
        "watcher": None,
        "started_at": time.time(),
    }

    def _load_and_analyze() -> Dict[str, Any]:
        """Load data file and run analysis."""
        df = load_data(state["file_path"], state["file_type"])
        results = analyzer.analyze(df)

        # Generate charts
        if chart_engine and PLOTLY_AVAILABLE:
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if numeric_cols:
                results["chart_distribution"] = chart_engine.histogram(
                    df, numeric_cols[0]
                )
            if len(numeric_cols) >= 2:
                results["chart_correlation"] = chart_engine.correlation_heatmap(df)
            anomalies = results.get("current", {}).get("anomalies", [])
            if anomalies and len(numeric_cols) >= 2:
                results["chart_anomalies"] = chart_engine.anomaly_scatter(
                    df, anomalies
                )

        state["latest_results"] = results
        return results

    async def _on_file_change(path: str):
        """Handle file change: re-analyze and broadcast."""
        try:
            results = _load_and_analyze()
            serialized = _serialize_results(results)
            # Include chart data
            for key in ("chart_distribution", "chart_correlation", "chart_anomalies"):
                if key in results:
                    serialized[key] = results[key]
            await manager.broadcast({
                "type": "analysis_update",
                "data": serialized,
            })
        except Exception as e:
            logger.error(f"Analysis on file change failed: {e}")
            await manager.broadcast({
                "type": "status",
                "data": {"message": f"Error: {e}"},
            })

    @app.on_event("startup")
    async def startup():
        # Initial analysis
        try:
            _load_and_analyze()
        except Exception as e:
            logger.error(f"Initial analysis failed: {e}")

        # Start file watcher
        if watch:
            watcher = FileWatcher(
                file_path, interval=watch_interval, on_change=_on_file_change
            )
            state["watcher"] = watcher
            await watcher.start()

    @app.on_event("shutdown")
    async def shutdown():
        watcher = state.get("watcher")
        if watcher:
            await watcher.stop()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return get_dashboard_html()

    @app.get("/api/status")
    async def api_status():
        results = state.get("latest_results")
        return {
            "status": "active",
            "file": state["file_path"],
            "watching": state.get("watcher") is not None,
            "analysis_count": analyzer.analysis_count,
            "uptime": time.time() - state["started_at"],
            "connected_clients": len(manager.active_connections),
            "has_results": results is not None,
        }

    @app.get("/api/charts/{chart_type}")
    async def api_chart(chart_type: str):
        results = state.get("latest_results")
        if not results:
            return JSONResponse({"error": "No analysis results yet"}, status_code=404)
        key = f"chart_{chart_type}"
        if key in results:
            return results[key]
        return JSONResponse(
            {"error": f"Chart type '{chart_type}' not available"},
            status_code=404,
        )

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await manager.connect(websocket)
        try:
            # Send current state on connect
            results = state.get("latest_results")
            if results:
                serialized = _serialize_results(results)
                for key in ("chart_distribution", "chart_correlation", "chart_anomalies"):
                    if key in results:
                        serialized[key] = results[key]
                await websocket.send_json({
                    "type": "analysis_update",
                    "data": serialized,
                })

            # Keep connection alive, handle client messages
            while True:
                data = await websocket.receive_text()
                msg = json.loads(data)
                if msg.get("type") == "refresh":
                    results = _load_and_analyze()
                    serialized = _serialize_results(results)
                    for key in ("chart_distribution", "chart_correlation", "chart_anomalies"):
                        if key in results:
                            serialized[key] = results[key]
                    await websocket.send_json({
                        "type": "analysis_update",
                        "data": serialized,
                    })
        except WebSocketDisconnect:
            manager.disconnect(websocket)
        except Exception:
            manager.disconnect(websocket)

    return app
