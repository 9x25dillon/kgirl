"""
HuggingFace transformers backend for offline LLM inference.
No internet required - uses locally cached models.
"""

import logging
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


class TransformerLLM:
    """HuggingFace transformers in offline mode - no internet required."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "auto",
        load_in_4bit: bool = True,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ):
        """
        Initialize the transformer LLM.

        Args:
            model_name: HuggingFace model name (must be pre-downloaded)
            device: Device to use ('auto', 'cpu', 'cuda', 'cuda:0', etc.)
            load_in_4bit: Whether to use 4-bit quantization
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        """
        self.model_name = model_name
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.max_tokens = max_tokens
        self.temperature = temperature

        self.model = None
        self.tokenizer = None
        self._loaded = False
        self._load_error = None

    def load(self) -> bool:
        """
        Lazy load model (only when first query).

        Returns:
            True if loaded successfully, False otherwise
        """
        if self._loaded:
            return True

        if self._load_error:
            return False

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"Loading model: {self.model_name}")

            # Configure quantization if requested and available
            quantization_config = None
            if self.load_in_4bit:
                try:
                    from transformers import BitsAndBytesConfig
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                except ImportError:
                    logger.warning("bitsandbytes not available, loading without quantization")

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=True,  # OFFLINE ONLY
                trust_remote_code=True,
            )

            # Set pad token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Determine device
            if self.device == "auto":
                import torch
                device_map = "auto" if torch.cuda.is_available() else "cpu"
            else:
                device_map = self.device

            # Load model
            model_kwargs = {
                "local_files_only": True,  # OFFLINE ONLY
                "trust_remote_code": True,
            }

            if device_map != "cpu":
                model_kwargs["device_map"] = device_map
                model_kwargs["torch_dtype"] = torch.float16
                if quantization_config:
                    model_kwargs["quantization_config"] = quantization_config

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs,
            )

            # Move to CPU if needed
            if device_map == "cpu":
                self.model = self.model.to("cpu")

            self._loaded = True
            logger.info("Model loaded successfully")
            return True

        except Exception as e:
            self._load_error = str(e)
            logger.error(f"Failed to load model: {e}")
            return False

    def is_available(self) -> bool:
        """Check if model can be loaded."""
        if self._loaded:
            return True
        if self._load_error:
            return False

        # Try to check if model files exist
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained(self.model_name, local_files_only=True)
            return True
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Generate response from prompt.

        Args:
            prompt: User prompt
            max_tokens: Override default max tokens
            temperature: Override default temperature
            system_prompt: Optional system prompt

        Returns:
            Generated text response
        """
        if not self.load():
            raise RuntimeError(f"Model not available: {self._load_error}")

        import torch

        max_tokens = max_tokens or self.max_tokens
        temperature = temperature or self.temperature

        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Apply chat template
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback for models without chat template
            text = prompt
            if system_prompt:
                text = f"{system_prompt}\n\n{prompt}"

        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)

        # Move to model device
        if hasattr(self.model, "device"):
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return response.strip()

    def get_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "load_in_4bit": self.load_in_4bit,
            "loaded": self._loaded,
            "available": self.is_available(),
            "error": self._load_error,
        }


class RuleBasedFallback:
    """Fallback when no LLM model available - pattern matching for query parsing."""

    PATTERNS = {
        "summary": ["summary", "overview", "describe", "what is", "tell me about", "info"],
        "correlation": ["correlation", "correlated", "related", "relationship", "correlate", "association"],
        "distribution": ["distribution", "histogram", "spread", "range", "how distributed"],
        "anomaly": ["anomaly", "anomalies", "outlier", "outliers", "unusual", "strange", "weird", "abnormal"],
        "trend": ["trend", "trends", "over time", "change", "growth", "decline", "increase", "decrease", "temporal"],
        "compare": ["compare", "comparison", "difference", "versus", "vs", "between"],
        "statistics": ["statistics", "stats", "mean", "average", "median", "std", "variance"],
        "missing": ["missing", "null", "empty", "na", "nan"],
        "top": ["top", "highest", "largest", "maximum", "max", "best"],
        "bottom": ["bottom", "lowest", "smallest", "minimum", "min", "worst"],
        "count": ["count", "how many", "number of", "total"],
        "filter": ["where", "filter", "only", "with", "having", "condition"],
        "group": ["group", "by", "per", "for each", "breakdown"],
    }

    COLUMN_PATTERNS = {
        "all": ["all", "every", "each"],
        "numeric": ["numeric", "numerical", "numbers", "quantitative"],
        "categorical": ["categorical", "category", "categories", "qualitative"],
    }

    def parse_intent(self, query: str) -> str:
        """
        Parse query to determine intent.

        Args:
            query: Natural language query

        Returns:
            Intent string
        """
        query_lower = query.lower()

        for intent, keywords in self.PATTERNS.items():
            if any(kw in query_lower for kw in keywords):
                return intent

        return "summary"  # default

    def extract_columns(self, query: str, available_columns: List[str]) -> List[str]:
        """
        Extract column references from query.

        Args:
            query: Natural language query
            available_columns: List of available column names

        Returns:
            List of referenced column names
        """
        query_lower = query.lower()
        found_columns = []

        # Check for explicit column mentions
        for col in available_columns:
            col_lower = col.lower()
            # Check exact match or with underscores converted to spaces
            if col_lower in query_lower or col_lower.replace("_", " ") in query_lower:
                found_columns.append(col)

        # Check for column type patterns
        for pattern, keywords in self.COLUMN_PATTERNS.items():
            if any(kw in query_lower for kw in keywords):
                if pattern == "all":
                    return available_columns
                # Would need DataFrame type info for numeric/categorical

        return found_columns

    def parse_query(
        self,
        query: str,
        available_columns: List[str],
    ) -> Dict[str, Any]:
        """
        Parse a natural language query.

        Args:
            query: Natural language query
            available_columns: List of available column names

        Returns:
            Parsed query information
        """
        intent = self.parse_intent(query)
        columns = self.extract_columns(query, available_columns)

        # Extract limit if mentioned
        import re
        limit_match = re.search(r"\b(top|first|last)\s+(\d+)\b", query.lower())
        limit = int(limit_match.group(2)) if limit_match else None

        # Extract threshold if mentioned
        threshold_match = re.search(r"\b(threshold|above|below|greater|less)\s+(\d+\.?\d*)\b", query.lower())
        threshold = float(threshold_match.group(2)) if threshold_match else None

        return {
            "intent": intent,
            "columns": columns,
            "limit": limit,
            "threshold": threshold,
            "confidence": 0.7,  # Lower confidence for rule-based
        }


# Global instance with lazy loading
_llm_instance: Optional[TransformerLLM] = None
_fallback_instance: Optional[RuleBasedFallback] = None


def get_llm(use_fallback: bool = False) -> TransformerLLM | RuleBasedFallback:
    """
    Get the LLM instance.

    Args:
        use_fallback: If True, return rule-based fallback instead

    Returns:
        LLM or fallback instance
    """
    global _llm_instance, _fallback_instance

    if use_fallback:
        if _fallback_instance is None:
            _fallback_instance = RuleBasedFallback()
        return _fallback_instance

    if _llm_instance is None:
        from ..config import get_config
        config = get_config()
        _llm_instance = TransformerLLM(
            model_name=config.llm_model_name,
            device=config.llm_device,
            load_in_4bit=config.llm_load_in_4bit,
            max_tokens=config.llm_max_tokens,
            temperature=config.llm_temperature,
        )

    return _llm_instance


def reset_llm() -> None:
    """Reset the global LLM instance."""
    global _llm_instance
    _llm_instance = None
