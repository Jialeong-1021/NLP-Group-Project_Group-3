"""Hugging Face Transformers 4-bit (+ optional PEFT QLoRA adapter) backend."""

from __future__ import annotations

import gc
import platform
import time
from pathlib import Path
from typing import Any

from src.backends.base import BaseBackend, InferenceResult


class HuggingFaceBackend(BaseBackend):
    """Runs Qwen2.5 instruct models in 4-bit NF4 precision with optional LoRA adapter."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.model_name = model_id
        self.adapter_path = adapter_path

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        has_cuda = torch.cuda.is_available()
        compute_dtype = (
            torch.bfloat16
            if (has_cuda and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        model_kwargs: dict[str, Any] = {
            "device_map": "auto" if has_cuda else None,
        }
        if load_in_4bit and has_cuda:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            model_kwargs["torch_dtype"] = compute_dtype if has_cuda else torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

        if adapter_path:
            adapter_dir = Path(adapter_path)
            looks_local = (
                adapter_dir.exists()
                or adapter_path.startswith(("models/", "models\\", "./", ".\\", "/", "\\"))
                or (len(adapter_path) > 1 and adapter_path[1] == ":")
            )
            if looks_local and not (adapter_dir / "adapter_config.json").exists():
                raise FileNotFoundError(
                    f"PEFT adapter not found at {adapter_path!r} (missing adapter_config.json). "
                    "Finish running C5 QLoRA training (`src/finetune_qlora.py`) before evaluating C5."
                )

            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            self.model = base_model

        self.model.eval()
        # Clear sampling flags so greedy decoding emits no conflicting-parameter warnings
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 5,
    ) -> InferenceResult:
        """Apply chat template and run deterministic greedy decoding."""
        torch = self.torch
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        generated_ids = outputs[0][input_tokens:]
        output_tokens = int(generated_ids.shape[0])
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return InferenceResult(
            raw_output=raw_output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            seconds_taken=round(elapsed, 4),
        )

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int = 5,
    ) -> list[InferenceResult]:
        """Left-padded batched greedy decoding with automatic OOM split fallback."""
        if not messages_list:
            return []
        if len(messages_list) == 1:
            return [self.generate(messages_list[0], max_new_tokens=max_new_tokens)]

        torch = self.torch
        prompt_texts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in messages_list
        ]
        inputs = self.tokenizer(prompt_texts, return_tensors="pt", padding=True)
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        padded_len = int(inputs["input_ids"].shape[1])

        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        except torch.cuda.OutOfMemoryError:
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(messages_list) // 2
            return self.generate_batch(
                messages_list[:mid], max_new_tokens=max_new_tokens
            ) + self.generate_batch(
                messages_list[mid:], max_new_tokens=max_new_tokens
            )

        per_item_sec = round(elapsed / len(messages_list), 4)
        pad_id = self.tokenizer.pad_token_id
        results: list[InferenceResult] = []
        for i in range(len(messages_list)):
            input_tokens = int(inputs["attention_mask"][i].sum().item())
            gen_ids = outputs[i][padded_len:]
            output_tokens = (
                int((gen_ids != pad_id).sum().item())
                if pad_id is not None
                else int(gen_ids.shape[0])
            )
            raw_output = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results.append(
                InferenceResult(
                    raw_output=raw_output,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    seconds_taken=per_item_sec,
                )
            )
        del inputs, outputs
        return results

    def get_hardware_info(self) -> dict[str, Any]:
        torch = self.torch
        info: dict[str, Any] = {
            "backend": "hf",
            "model_name": self.model_name,
            "adapter_path": self.adapter_path,
            "os": platform.platform(),
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info["gpu_name"] = props.name
            info["gpu_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_max_allocated_gb"] = round(
                torch.cuda.max_memory_allocated(idx) / (1024**3), 2
            )
        return info

    def close(self) -> None:
        torch = self.torch
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
