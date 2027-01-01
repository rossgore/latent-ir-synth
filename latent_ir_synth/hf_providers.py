"""Standalone Hugging Face local provider and consortium config loader."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from .prompts import (
    SYNTH_SYSTEM_PROMPT,
    build_consortium_reasoning_prompt,
    build_repair_user_prompt,
    build_synth_user_prompt,
)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output, tolerating markdown fences."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        if start == -1:
            raise
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
        return obj


class HuggingFaceLocalProvider:
    """Run a standalone Hugging Face CausalLM (with PEFT LoRA adapter support) locally."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        trust_remote_code: bool = False,
        generate_fn: Callable[[str, str], str] | None = None,
    ):
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.trust_remote_code = trust_remote_code
        self._generate_fn = generate_fn
        self._tokenizer = None
        self._model = None
        suffix = f"+lora({Path(adapter_path).name})" if adapter_path else ""
        self.name = f"hf_local:{model_id}{suffix}"

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceLocalProvider requires 'torch' and 'transformers'. "
                "Install them in your GPU environment or use an OpenAI-compatible local server."
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
        )
        load_kwargs: dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit loading requires 'bitsandbytes' and 'transformers'."
                ) from exc
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            )
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a LoRA adapter requires 'peft'."
                ) from exc
            base_model = PeftModel.from_pretrained(base_model, self.adapter_path)
        base_model.eval()
        self._model = base_model

    def _raw_generate(self, system_prompt: str, user_prompt: str) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(system_prompt, user_prompt)
        self._load()
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template") and self._tokenizer.chat_template:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0][prompt_len:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _call(self, user_prompt: str) -> dict[str, Any]:
        return extract_json_object(self._raw_generate(SYNTH_SYSTEM_PROMPT, user_prompt))

    def generate(
        self,
        spec: dict[str, Any],
        capability_profile: dict[str, Any],
        few_shot_examples: list | None = None,
    ) -> dict[str, Any]:
        return self._call(build_synth_user_prompt(spec, capability_profile, few_shot_examples))

    def repair(
        self,
        spec: dict[str, Any],
        capability_profile: dict[str, Any],
        prior_program: dict[str, Any],
        verdict: dict[str, Any],
    ) -> dict[str, Any]:
        return self._call(build_repair_user_prompt(spec, capability_profile, prior_program, verdict))

    def reason(
        self,
        spec: dict[str, Any],
        capability_profile: dict[str, Any],
        member_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._call(build_consortium_reasoning_prompt(spec, capability_profile, member_results))


def build_provider_from_config(entry: dict[str, Any]):
    """Instantiate a provider from a declarative consortium member or reasoner entry."""
    from .pipeline import OpenAIProvider, ReplayProvider

    kind = entry.get("kind", "").strip().lower()
    if kind == "hf_local":
        return HuggingFaceLocalProvider(
            model_id=entry["model_id"],
            adapter_path=entry.get("adapter_path"),
            load_in_4bit=bool(entry.get("load_in_4bit", True)),
            device_map=entry.get("device_map", "auto"),
            max_new_tokens=int(entry.get("max_new_tokens", 2048)),
            temperature=float(entry.get("temperature", 0.0)),
            trust_remote_code=bool(entry.get("trust_remote_code", False)),
        )
    if kind == "openai":
        api_key = entry.get("api_key") or os.environ.get(entry.get("api_key_env", "OPENAI_API_KEY"), "local-server")
        return OpenAIProvider(
            model=entry["model"],
            base_url=entry.get("base_url", "http://127.0.0.1:8000/v1"),
            api_key=api_key,
        )
    if kind == "replay":
        return ReplayProvider()
    raise ValueError(f"Unsupported provider kind in consortium config: {kind!r}")


def load_consortium_config(path: Path) -> dict[str, Any]:
    """Load and validate a consortium JSON configuration file."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    members = cfg.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("Consortium config must contain a non-empty 'members' list.")
    return cfg
