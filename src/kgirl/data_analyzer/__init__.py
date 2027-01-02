"""
kgirl Data Analyzer - Offline CLI Data Analysis Tool
=====================================================

A full-featured, fully offline CLI data analyzer for:
- Exploratory Analysis - finding patterns and generating insights
- LLM-Powered Q&A - natural language queries (using HuggingFace transformers, offline)
- Visualization - static and interactive charts
- Real-Time Streaming - live dashboard with file watching

Key Features:
- 100% offline operation - no external APIs or internet required
- CLI-only interface + optional live web dashboard
- HuggingFace transformers for local LLM
- Pipeline integration with kgirl orchestrator

Usage:
    python -m kgirl.data_analyzer <command> [options]

Commands:
    load        Load a dataset
    list        List all loaded datasets
    summary     Dataset overview
    stats       Descriptive statistics
    correlate   Correlation analysis
    anomalies   Detect outliers
    trends      Time series trends
    patterns    Pattern discovery
    insights    Auto-generate insights
    ask         Natural language query
    export      Export results
    visualize   Generate charts and plots
    watch       Watch a file for changes
    dashboard   Launch live analysis dashboard
"""

__version__ = "2.0.0"
__author__ = "kgirl team"

from .config import AnalyzerConfig, get_config

__all__ = [
    "AnalyzerConfig",
    "get_config",
    "__version__",
]
