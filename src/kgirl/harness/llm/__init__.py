"""Model backends. Nothing here decides *which* model to use — see hermes.router."""

from .anthropic_backend import DEFAULT_SCOUT_MODEL, AnthropicBackend
from .base import Backend, BackendError, Completion, Message
from .ollama_backend import OllamaBackend
from .openai_backend import OpenAICompatBackend
from .scripted import ScriptedBackend
from .tauls_backend import TAULSBackend
from .weights import SITUATION_PRESETS, TAULS_QUANTS, WeightEntry, WeightRegistry

__all__ = ["Backend", "BackendError", "Completion", "Message", "AnthropicBackend", "OllamaBackend",
           "OpenAICompatBackend", "ScriptedBackend", "TAULSBackend", "WeightEntry", "WeightRegistry",
           "SITUATION_PRESETS", "TAULS_QUANTS", "DEFAULT_SCOUT_MODEL"]
