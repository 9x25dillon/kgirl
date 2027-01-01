"""
Configuration settings for the data analyzer.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List


@dataclass
class AnalyzerConfig:
    """Configuration for the data analyzer."""

    # Database settings
    db_path: Path = field(default_factory=lambda: Path.home() / ".kgirl" / "analyzer.db")

    # Data cache settings
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".kgirl" / "cache")
    max_cache_size_mb: int = 500

    # LLM settings
    llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    llm_device: str = "auto"
    llm_load_in_4bit: bool = True
    llm_max_tokens: int = 512
    llm_temperature: float = 0.7

    # Analysis settings
    default_correlation_threshold: float = 0.5
    default_anomaly_threshold: float = 3.0
    default_anomaly_method: str = "zscore"
    max_rows_in_memory: int = 1_000_000

    # Output settings
    default_output_format: str = "table"
    max_display_rows: int = 100
    max_display_columns: int = 20

    # Visualization settings
    viz_theme: str = "default"
    viz_default_format: str = "png"
    viz_figure_width: float = 12.0
    viz_figure_height: float = 8.0
    viz_dpi: int = 100

    # Streaming settings
    streaming_host: str = "127.0.0.1"
    streaming_port: int = 8090
    streaming_watch_interval: float = 2.0

    # Supported file types
    supported_formats: List[str] = field(default_factory=lambda: [
        "csv", "json", "parquet", "xlsx", "sqlite"
    ])

    def __post_init__(self):
        """Ensure directories exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "AnalyzerConfig":
        """Create config from environment variables."""
        return cls(
            db_path=Path(os.getenv("KGIRL_ANALYZER_DB", str(Path.home() / ".kgirl" / "analyzer.db"))),
            cache_dir=Path(os.getenv("KGIRL_ANALYZER_CACHE", str(Path.home() / ".kgirl" / "cache"))),
            llm_model_name=os.getenv("KGIRL_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
            llm_device=os.getenv("KGIRL_LLM_DEVICE", "auto"),
            llm_load_in_4bit=os.getenv("KGIRL_LLM_4BIT", "true").lower() == "true",
        )


# Global configuration instance
_config: Optional[AnalyzerConfig] = None


def get_config() -> AnalyzerConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = AnalyzerConfig.from_env()
    return _config


def set_config(config: AnalyzerConfig) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
