"""Inference backend abstractions and factory helpers."""

from __future__ import annotations

from src.backends.base import BaseBackend, InferenceResult
from src.backends.ollama_backend import OllamaBackend


def create_backend(
    backend_name: str,
    model_name: str,
    adapter_path: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
) -> BaseBackend:
    """Instantiate an inference backend ('ollama' or 'hf')."""
    name = backend_name.lower().strip()
    if name == "ollama":
        if adapter_path:
            raise ValueError(
                "Ollama backend does not load Hugging Face PEFT adapters directly. "
                "Use `--backend hf --adapter-path ...` (e.g. on Colab) for C5."
            )
        return OllamaBackend(model_name=model_name, base_url=ollama_url)
    if name == "hf":
        from src.backends.hf_backend import HuggingFaceBackend

        return HuggingFaceBackend(model_id=model_name, adapter_path=adapter_path)
    raise ValueError(f"Unsupported backend={backend_name!r}; expected 'ollama' or 'hf'")


__all__ = ["BaseBackend", "InferenceResult", "OllamaBackend", "create_backend"]
