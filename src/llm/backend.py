"""
Unified LLM backend for Google Colab / Kaggle:
Supports both `vllm` (fast batching on L4+) and `transformers` (T4 / CPU fallback),
with automatic Qwen3.5 thinking-tag cleanup and chat-template handling.
"""

from __future__ import annotations

import gc
import os
import re
from typing import Any, Dict, List, Optional


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class LLMBackend:
    def __init__(
        self,
        model_name: str,
        backend: str = "auto",
        load_in_4bit: bool = False,
        max_model_len: int = 3072,
        gpu_memory_utilization: float = 0.88,
        enable_thinking: bool = False,
        token: Optional[str] = None,
    ):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.token = token or os.environ.get("HF_TOKEN") or None

        if backend == "auto":
            try:
                import vllm  # noqa: F401
                import torch
                backend = "vllm" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "transformers"
            except ImportError:
                backend = "transformers"

        self.backend = backend
        self.llm = None
        self.model = None
        self.tokenizer = None

        if self.backend == "vllm":
            import torch
            from vllm import LLM

            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "half"
            self.llm = LLM(
                model=model_name,
                dtype=dtype,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                trust_remote_code=True,
            )
            self.tokenizer = self.llm.get_tokenizer()
        elif self.backend == "transformers":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True, token=self.token
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            kwargs: Dict[str, Any] = {
                "device_map": "auto",
                "trust_remote_code": True,
                "token": self.token,
            }
            if load_in_4bit and torch.cuda.is_available():
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            elif torch.cuda.is_available():
                kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _format_chat(self, messages: List[Dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except Exception:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                sys_msg = "\n".join(m["content"] for m in messages if m["role"] == "system")
                usr_msg = "\n".join(m["content"] for m in messages if m["role"] != "system")
                merged = [{"role": "user", "content": (sys_msg + "\n\n" + usr_msg).strip()}]
                return self.tokenizer.apply_chat_template(
                    merged, tokenize=False, add_generation_prompt=True
                )

    def batch_generate(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> List[str]:
        if not messages_list:
            return []

        if self.backend == "vllm":
            from vllm import SamplingParams

            prompts = [self._format_chat(m) for m in messages_list]
            params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
            outputs = self.llm.generate(prompts, params)
            return [strip_thinking(o.outputs[0].text) for o in outputs]

        import torch

        results: List[str] = []
        for msgs in messages_list:
            prompt = self._format_chat(msgs)
            enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            gen_ids = out[0][enc["input_ids"].shape[1] :]
            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(strip_thinking(txt))
        return results

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        return self.batch_generate(
            [messages], max_new_tokens=max_new_tokens, temperature=temperature
        )[0]

    def close(self) -> None:
        del self.llm
        del self.model
        self.llm = None
        self.model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_llm_backend(model_name: str, **kwargs: Any) -> LLMBackend:
    return LLMBackend(model_name=model_name, **kwargs)
