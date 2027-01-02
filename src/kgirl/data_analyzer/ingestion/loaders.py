"""
Data loaders for various file formats.
All loaders work with local files only - no network access.
"""

import sqlite3
from pathlib import Path
from typing import Union, Optional, Callable, Dict
import pandas as pd


class DataLoaderFactory:
    """Factory for loading data from various local file formats."""

    @classmethod
    def _load_csv(cls, path: Path, **kwargs) -> pd.DataFrame:
        """Load CSV file."""
        return pd.read_csv(path, **kwargs)

    @classmethod
    def _load_json(cls, path: Path, **kwargs) -> pd.DataFrame:
        """Load JSON file."""
        return pd.read_json(path, **kwargs)

    @classmethod
    def _load_parquet(cls, path: Path, **kwargs) -> pd.DataFrame:
        """Load Parquet file."""
        return pd.read_parquet(path, **kwargs)

    @classmethod
    def _load_excel(cls, path: Path, **kwargs) -> pd.DataFrame:
        """Load Excel file."""
        return pd.read_excel(path, **kwargs)

    @classmethod
    def _load_sqlite(cls, path: Path, table: Optional[str] = None, **kwargs) -> pd.DataFrame:
        """Load from SQLite database."""
        conn = sqlite3.connect(str(path))
        try:
            if table:
                query = f"SELECT * FROM {table}"
            else:
                # Get first table
                cursor = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name LIMIT 1"
                )
                table_name = cursor.fetchone()
                if table_name:
                    query = f"SELECT * FROM {table_name[0]}"
                else:
                    raise ValueError("No tables found in SQLite database")
            return pd.read_sql(query, conn, **kwargs)
        finally:
            conn.close()

    @classmethod
    def _get_loaders(cls) -> Dict[str, Callable]:
        """Get the loader mapping, resolved to bound methods."""
        loaders = {
            "csv": cls._load_csv,
            "json": cls._load_json,
            "parquet": cls._load_parquet,
            "xlsx": cls._load_excel,
            "xls": cls._load_excel,
            "sqlite": cls._load_sqlite,
            "db": cls._load_sqlite,
        }
        loaders.update(cls._custom_loaders)
        return loaders

    @classmethod
    def get_supported_formats(cls) -> list:
        """Get list of supported file formats."""
        return list(cls._get_loaders().keys())

    @classmethod
    def detect_format(cls, path: Union[str, Path]) -> Optional[str]:
        """Detect file format from extension."""
        path = Path(path)
        ext = path.suffix.lower().lstrip(".")
        if ext in cls._get_loaders():
            return ext
        # Check for known variations
        ext_mapping = {
            "tsv": "csv",
            "jsonl": "json",
            "pq": "parquet",
        }
        return ext_mapping.get(ext)

    @classmethod
    def load(
        cls,
        source: Union[str, Path],
        source_type: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Load data from a local file.

        Args:
            source: Path to the data file
            source_type: File type (auto-detected if not specified)
            **kwargs: Additional arguments passed to the loader

        Returns:
            Loaded DataFrame

        Raises:
            ValueError: If file type is not supported
            FileNotFoundError: If file does not exist
        """
        path = Path(source)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Auto-detect format if not specified
        if source_type is None:
            source_type = cls.detect_format(path)

        if source_type is None:
            raise ValueError(
                f"Cannot detect file type for: {path}. "
                f"Supported formats: {cls.get_supported_formats()}"
            )

        source_type = source_type.lower()
        loaders = cls._get_loaders()
        if source_type not in loaders:
            raise ValueError(
                f"Unsupported file type: {source_type}. "
                f"Supported formats: {cls.get_supported_formats()}"
            )

        loader = loaders[source_type]

        # Handle special kwargs for specific formats
        if source_type == "csv" and "sep" not in kwargs:
            # Auto-detect TSV
            if path.suffix.lower() == ".tsv":
                kwargs["sep"] = "\t"

        return loader(path, **kwargs)

    # Custom loader overrides
    _custom_loaders: Dict[str, Callable[[Path], pd.DataFrame]] = {}

    @classmethod
    def register_loader(
        cls,
        format_name: str,
        loader: Callable[[Path], pd.DataFrame]
    ) -> None:
        """Register a custom loader for a file format."""
        cls._custom_loaders[format_name.lower()] = loader


def load_data(
    source: Union[str, Path],
    source_type: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Convenience function to load data from a file.

    Args:
        source: Path to the data file
        source_type: File type (auto-detected if not specified)
        **kwargs: Additional arguments passed to the loader

    Returns:
        Loaded DataFrame
    """
    return DataLoaderFactory.load(source, source_type, **kwargs)


class DataFrameCache:
    """Simple in-memory cache for loaded DataFrames."""

    def __init__(self, max_size_mb: int = 500):
        self._cache: Dict[str, pd.DataFrame] = {}
        self._max_size_bytes = max_size_mb * 1024 * 1024
        self._current_size = 0

    def get(self, key: str) -> Optional[pd.DataFrame]:
        """Get a DataFrame from cache."""
        return self._cache.get(key)

    def put(self, key: str, df: pd.DataFrame) -> None:
        """Put a DataFrame in cache."""
        size = df.memory_usage(deep=True).sum()

        # Evict if needed
        while self._current_size + size > self._max_size_bytes and self._cache:
            oldest_key = next(iter(self._cache))
            self._evict(oldest_key)

        if size <= self._max_size_bytes:
            self._cache[key] = df
            self._current_size += size

    def _evict(self, key: str) -> None:
        """Evict a DataFrame from cache."""
        if key in self._cache:
            df = self._cache.pop(key)
            self._current_size -= df.memory_usage(deep=True).sum()

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._current_size = 0


# Global cache instance
_df_cache = DataFrameCache()


def get_cached_df(dataset_id: str) -> Optional[pd.DataFrame]:
    """Get a cached DataFrame by dataset ID."""
    return _df_cache.get(dataset_id)


def cache_df(dataset_id: str, df: pd.DataFrame) -> None:
    """Cache a DataFrame."""
    _df_cache.put(dataset_id, df)
