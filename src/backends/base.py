"""Base classes for LLM inference backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class InferenceResult:
    """Result returned by a single model generation call."""

    raw_output: str
    input_tokens: int
    output_tokens: int
    seconds_taken: float


class BaseBackend(ABC):
    """Abstract interface for local (Ollama) and Colab/HF inference backends."""

    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 5,
    ) -> InferenceResult:
        """Run deterministic greedy generation for a chat message list."""

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int = 5,
    ) -> list[InferenceResult]:
        """Run greedy generation for a batch of chat message lists."""
        return [
            self.generate(messages, max_new_tokens=max_new_tokens)
            for messages in messages_list
        ]

    @abstractmethod
    def get_hardware_info(self) -> dict[str, Any]:
        """Return hardware and runtime metadata for experiment logging."""

    def close(self) -> None:
        """Release model/GPU resources if applicable."""
