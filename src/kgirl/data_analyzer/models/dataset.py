"""
SQLModel definitions for the data analyzer.
"""

import json
from datetime import datetime
from typing import Optional, List, Any, Dict
from sqlmodel import SQLModel, Field, create_engine, Session, select
from pathlib import Path

from ..config import get_config


class Dataset(SQLModel, table=True):
    """Represents a loaded dataset."""

    __tablename__ = "datasets"

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_id: str = Field(index=True, unique=True)
    name: str = Field(index=True)
    source_path: str
    source_type: str  # csv, json, parquet, xlsx, sqlite
    row_count: int
    column_count: int
    schema_json: str  # Column metadata as JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def schema(self) -> List[Dict[str, Any]]:
        """Parse schema JSON."""
        return json.loads(self.schema_json)

    @schema.setter
    def schema(self, value: List[Dict[str, Any]]) -> None:
        """Set schema from dict."""
        self.schema_json = json.dumps(value)

    def get_column_names(self) -> List[str]:
        """Get list of column names."""
        return [col["name"] for col in self.schema]

    def get_column_types(self) -> Dict[str, str]:
        """Get column name to type mapping."""
        return {col["name"]: col["dtype"] for col in self.schema}


class DatasetColumn(SQLModel, table=True):
    """Metadata for a single column in a dataset."""

    __tablename__ = "dataset_columns"

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_id: str = Field(index=True)
    name: str
    dtype: str
    nullable: bool = True
    unique_count: int = 0
    null_count: int = 0
    min_value: Optional[str] = None
    max_value: Optional[str] = None
    mean_value: Optional[float] = None
    std_value: Optional[float] = None


class AnalysisResult(SQLModel, table=True):
    """Stores analysis results for caching."""

    __tablename__ = "analysis_results"

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_id: str = Field(index=True)
    analysis_type: str  # stats, correlation, anomaly, trend, pattern, insight
    parameters_json: str = "{}"  # Analysis parameters
    results_json: str  # Results as JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def parameters(self) -> Dict[str, Any]:
        """Parse parameters JSON."""
        return json.loads(self.parameters_json)

    @parameters.setter
    def parameters(self, value: Dict[str, Any]) -> None:
        """Set parameters from dict."""
        self.parameters_json = json.dumps(value)

    @property
    def results(self) -> Dict[str, Any]:
        """Parse results JSON."""
        return json.loads(self.results_json)

    @results.setter
    def results(self, value: Dict[str, Any]) -> None:
        """Set results from dict."""
        self.results_json = json.dumps(value, default=str)


class Insight(SQLModel, table=True):
    """Auto-generated insights about datasets."""

    __tablename__ = "insights"

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_id: str = Field(index=True)
    insight_type: str  # anomaly, trend, correlation, distribution, quality
    title: str
    description: str
    severity: str = "info"  # info, warning, critical
    confidence: float = 1.0
    details_json: str = "{}"
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def details(self) -> Dict[str, Any]:
        """Parse details JSON."""
        return json.loads(self.details_json)

    @details.setter
    def details(self, value: Dict[str, Any]) -> None:
        """Set details from dict."""
        self.details_json = json.dumps(value, default=str)


# Database engine management
_engine = None


def get_engine():
    """Get or create the database engine."""
    global _engine
    if _engine is None:
        config = get_config()
        db_url = f"sqlite:///{config.db_path}"
        _engine = create_engine(db_url, echo=False)
    return _engine


def init_db() -> None:
    """Initialize the database tables."""
    engine = get_engine()
    SQLModel.metadata.create_all(engine)


def get_session() -> Session:
    """Get a database session."""
    return Session(get_engine())


# Repository functions
def save_dataset(dataset: Dataset) -> Dataset:
    """Save or update a dataset."""
    with get_session() as session:
        # Check if exists
        existing = session.exec(
            select(Dataset).where(Dataset.dataset_id == dataset.dataset_id)
        ).first()

        if existing:
            # Update
            existing.name = dataset.name
            existing.source_path = dataset.source_path
            existing.source_type = dataset.source_type
            existing.row_count = dataset.row_count
            existing.column_count = dataset.column_count
            existing.schema_json = dataset.schema_json
            existing.updated_at = datetime.utcnow()
            session.add(existing)
            session.commit()
            session.refresh(existing)
            return existing
        else:
            # Create
            session.add(dataset)
            session.commit()
            session.refresh(dataset)
            return dataset


def get_dataset(name: str) -> Optional[Dataset]:
    """Get a dataset by name."""
    with get_session() as session:
        return session.exec(
            select(Dataset).where(Dataset.name == name)
        ).first()


def get_dataset_by_id(dataset_id: str) -> Optional[Dataset]:
    """Get a dataset by ID."""
    with get_session() as session:
        return session.exec(
            select(Dataset).where(Dataset.dataset_id == dataset_id)
        ).first()


def list_datasets() -> List[Dataset]:
    """List all datasets."""
    with get_session() as session:
        return list(session.exec(select(Dataset)).all())


def delete_dataset(name: str) -> bool:
    """Delete a dataset by name."""
    with get_session() as session:
        dataset = session.exec(
            select(Dataset).where(Dataset.name == name)
        ).first()
        if dataset:
            # Delete related records
            session.exec(
                select(AnalysisResult).where(AnalysisResult.dataset_id == dataset.dataset_id)
            )
            for result in session.exec(select(AnalysisResult).where(AnalysisResult.dataset_id == dataset.dataset_id)):
                session.delete(result)
            for insight in session.exec(select(Insight).where(Insight.dataset_id == dataset.dataset_id)):
                session.delete(insight)
            session.delete(dataset)
            session.commit()
            return True
        return False


def save_analysis_result(result: AnalysisResult) -> AnalysisResult:
    """Save an analysis result."""
    with get_session() as session:
        session.add(result)
        session.commit()
        session.refresh(result)
        return result


def get_cached_analysis(
    dataset_id: str,
    analysis_type: str,
    parameters: Optional[Dict[str, Any]] = None
) -> Optional[AnalysisResult]:
    """Get cached analysis result if available."""
    with get_session() as session:
        query = select(AnalysisResult).where(
            AnalysisResult.dataset_id == dataset_id,
            AnalysisResult.analysis_type == analysis_type
        )
        if parameters:
            params_json = json.dumps(parameters, sort_keys=True)
            query = query.where(AnalysisResult.parameters_json == params_json)
        return session.exec(query.order_by(AnalysisResult.created_at.desc())).first()


def save_insight(insight: Insight) -> Insight:
    """Save an insight."""
    with get_session() as session:
        session.add(insight)
        session.commit()
        session.refresh(insight)
        return insight


def get_insights(dataset_id: str) -> List[Insight]:
    """Get all insights for a dataset."""
    with get_session() as session:
        return list(session.exec(
            select(Insight).where(Insight.dataset_id == dataset_id)
        ).all())
