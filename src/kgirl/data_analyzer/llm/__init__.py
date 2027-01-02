"""
Local LLM integration for natural language queries.
All processing done offline using HuggingFace transformers.
"""

from .transformer_backend import TransformerLLM, RuleBasedFallback, get_llm
from .query_parser import NLQueryParser, parse_query
from .narrator import ResultNarrator, narrate_results

__all__ = [
    "TransformerLLM",
    "RuleBasedFallback",
    "get_llm",
    "NLQueryParser",
    "parse_query",
    "ResultNarrator",
    "narrate_results",
]
