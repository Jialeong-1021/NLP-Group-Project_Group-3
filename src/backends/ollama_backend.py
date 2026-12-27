"""Local Ollama inference backend using Python standard library HTTP client."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from src.backends.base import BaseBackend, InferenceResult


def _detect_nvidia_gpu() -> str:
    """Best-effort query of local GPU via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "None"
    except Exception:
        return "Unavailable"


class OllamaBackend(BaseBackend):
    """Calls a locally running Ollama server via /api/chat."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: int = 120,
    ) -> None:
        self.model_name = model_name
        normalized = base_url.rstrip("/")
        # Avoid Windows IPv6 localhost connect timeout (~2.3s per request)
        normalized = normalized.replace("http://localhost:", "http://127.0.0.1:")
        normalized = normalized.replace("https://localhost:", "https://127.0.0.1:")
        if normalized in ("http://localhost", "https://localhost"):
            normalized = normalized.replace("localhost", "127.0.0.1")
        self.base_url = normalized
        self.timeout_seconds = timeout_seconds

    def check_connection_and_model(self) -> None:
        """Verify Ollama is reachable and the target model is available locally."""
        tags_url = f"{self.base_url}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Start the Ollama app or run `ollama serve` first."
            ) from exc

        installed = {m.get("name", "") for m in data.get("models", [])}
        # Ollama matches `model:latest` when no tag is given
        candidates = {self.model_name}
        if ":" not in self.model_name:
            candidates.add(f"{self.model_name}:latest")
        if not (installed & candidates):
            raise RuntimeError(
                f"Ollama model {self.model_name!r} is not pulled locally. "
                f"Installed models: {sorted(installed)}. "
                f"Run: `ollama pull {self.model_name}`"
            )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 5,
    ) -> InferenceResult:
        """Run deterministic greedy decoding against Ollama /api/chat."""
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": max_new_tokens,
                "seed": 42,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama HTTP {exc.code} for model {self.model_name!r}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Failed communicating with Ollama at {self.base_url}: {exc}"
            ) from exc
        elapsed = time.perf_counter() - start

        raw_output = str(data.get("message", {}).get("content", "")).strip()
        input_tokens = int(data.get("prompt_eval_count") or 0)
        output_tokens = int(data.get("eval_count") or 0)

        return InferenceResult(
            raw_output=raw_output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            seconds_taken=round(elapsed, 4),
        )

    def get_hardware_info(self) -> dict[str, Any]:
        return {
            "backend": "ollama",
            "model_name": self.model_name,
            "base_url": self.base_url,
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "gpu": _detect_nvidia_gpu(),
        }
