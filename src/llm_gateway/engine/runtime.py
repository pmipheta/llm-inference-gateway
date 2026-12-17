"""Blocking Transformers generation wrapped in thread-friendly helpers for ROCm."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from ..schemas import estimate_tokens

logger = logging.getLogger("llm_gateway.engine")

_DTYPE_NAMES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16", "float32": "float32", "fp32": "float32"}


class ModelRuntime:
    def __init__(self, alias: str, model_path: str, *, device: str, dtype: str, max_new_tokens_limit: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype not in _DTYPE_NAMES:
            raise ValueError(f"Unsupported dtype {dtype!r}")
        self.alias = alias
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = getattr(torch, _DTYPE_NAMES[dtype])
        self.max_new_tokens_limit = max_new_tokens_limit
        self._torch = torch
        self._lock = threading.Lock()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Configured device is CUDA/ROCm but torch.cuda.is_available() is False")
        started = time.perf_counter()
        logger.info("Loading model %s (%s) on %s as %s", alias, model_path, self.device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict[str, Any] = {"dtype": self.dtype, "low_cpu_mem_usage": True}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        except TypeError:
            # Older Transformers releases use torch_dtype instead of dtype.
            load_kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=self.dtype, low_cpu_mem_usage=True, **{})
        self.model.to(self.device)
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        self.max_positions = int(getattr(self.model.config, "max_position_embeddings", 32768) or 32768)
        self.eos_token_id = self.tokenizer.eos_token_id
        logger.info("Loaded %s in %.1fs", alias, self.load_seconds)

    def info(self) -> dict[str, Any]:
        torch = self._torch
        memory: dict[str, float] = {}
        if self.device.type == "cuda" and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(self.device)
            memory = {"free_gib": round(free / 2**30, 3), "total_gib": round(total / 2**30, 3)}
        return {
            "alias": self.alias,
            "model_path": self.model_path,
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "load_seconds": round(self.load_seconds, 3),
            "max_new_tokens_limit": self.max_new_tokens_limit,
            "max_positions": self.max_positions,
            "vram": memory,
        }

    def _generate_core(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
        stop: list[str] | None,
        streamer: Any | None = None,
    ) -> dict[str, Any]:
        torch = self._torch
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if prompt_tokens + max_new_tokens > self.max_positions:
            raise ValueError(
                f"Prompt plus requested output ({prompt_tokens}+{max_new_tokens}) exceeds model context {self.max_positions}"
            )
        sampling = temperature > 0.0
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": sampling,
            "pad_token_id": self.tokenizer.pad_token_id or self.eos_token_id,
        }
        if sampling:
            kwargs["temperature"] = float(temperature)
            kwargs["top_p"] = float(top_p)
        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
        if stop:
            kwargs["stop_strings"] = list(stop)
            kwargs["tokenizer"] = self.tokenizer
        if streamer is not None:
            kwargs["streamer"] = streamer
        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **kwargs)
        generated = outputs[0][prompt_tokens:]
        completion_tokens = int(generated.shape[0])
        content = self.tokenizer.decode(generated, skip_special_tokens=True)
        finish_reason = "stop"
        if completion_tokens >= max_new_tokens:
            last_token = int(generated[-1].item()) if completion_tokens else None
            if last_token != self.eos_token_id:
                finish_reason = "length"
        return {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "finish_reason": finish_reason,
        }

    def generate(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            return self._generate_core(
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                stop=stop,
            )

    async def stream_generate(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        from transformers.generation.streamers import TextIteratorStreamer

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        result_box: dict[str, Any] = {}
        error_box: dict[str, BaseException] = {}

        def worker() -> None:
            with self._lock:
                try:
                    result_box["result"] = self._generate_core(
                        messages=messages,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        stop=stop,
                        streamer=streamer,
                    )
                except BaseException as exc:  # propagate to the async consumer after the streamer is released
                    error_box["error"] = exc
                    try:
                        streamer.end()
                    except Exception:
                        pass

        thread = threading.Thread(target=worker, name=f"generate-{self.alias}", daemon=True)
        thread.start()
        try:
            while True:
                piece = await asyncio.to_thread(next, streamer, None)
                if piece is None:
                    break
                if piece:
                    yield {"content": piece}
            await asyncio.to_thread(thread.join)
            if error_box:
                error = error_box["error"]
                if isinstance(error, ValueError):
                    raise error
                raise RuntimeError(f"Generation failed for {self.alias}: {type(error).__name__}: {error}") from error
            yield {"result": result_box["result"]}
        finally:
            # If the consumer disconnects early the generation thread is allowed to finish so
            # model state and the per-model lock remain consistent for the next request.
            pass


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Used only in health/diagnostic contexts, never for billed usage."""
    return sum(estimate_tokens(message.get("content", "")) for message in messages)
