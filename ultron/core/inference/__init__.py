"""ULTRON inference engine: sampling and autoregressive generation."""
from .generate import GenerationConfig, generate, generate_tokens, stream_text
from .sampling import apply_repetition_penalty, sample_next, top_k_filter, top_p_filter

__all__ = ["GenerationConfig", "generate", "generate_tokens", "stream_text", "sample_next",
           "top_k_filter", "top_p_filter", "apply_repetition_penalty"]
