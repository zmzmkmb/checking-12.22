"""多 Provider (Gemini / Sonnet OpenAI 兼容接口) 多 API Key 自动轮换固定代码 LLM 客户端。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import OpenAI


def _supports_custom_temperature(model_name: str) -> bool:
    """Claude 5 系列（如 claude-sonnet-5-5）不支持非默认 temperature。"""
    low = model_name.lower()
    return not any(tag in low for tag in ("sonnet-5", "opus-5", "haiku-5"))


def load_provider_key_pool(
    provider: str = "gemini", dotenv_path: Path | str = ".env"
) -> tuple[list[str], str, str]:
    """安全加载 .env 中指定 provider 的 API Key 池、Base URL 与默认模型（绝不打印密钥）。"""
    load_dotenv(dotenv_path, override=False)
    prov = provider.lower().strip()
    keys: list[str] = []

    if prov == "gemini":
        prefix = "GEMINI"
        default_base = "https://generativelanguage.googleapis.com/v1beta/openai/"
        default_model_fallback = "gemini-3.1-flash-lite"
    elif prov == "sonnet":
        prefix = "SONNET"
        default_base = "https://api.sailapi.top/v1"
        default_model_fallback = "claude-sonnet-5-5"
    elif prov == "vllm":
        base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:18000/v1").strip().strip("'\"")
        default_model = os.getenv("VLLM_MODEL", "Qwen2.5-Coder-32B-Instruct-AWQ").strip().strip("'\"")
        api_key = os.getenv("VLLM_API_KEY", "EMPTY").strip().strip("'\"") or "EMPTY"
        return [api_key], base_url, default_model
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    raw_multi = os.getenv(f"{prefix}_API_KEYS", "")
    for item in raw_multi.split(","):
        val = item.strip().strip("'\"")
        if val and val not in keys:
            keys.append(val)

    single = os.getenv(f"{prefix}_API_KEY", "").strip().strip("'\"")
    if single and single not in keys:
        keys.append(single)
    for idx in range(1, 21):
        k_val = os.getenv(f"{prefix}_API_KEY_{idx}", "").strip().strip("'\"")
        if k_val and k_val not in keys:
            keys.append(k_val)

    if not keys:
        raise RuntimeError(f"未在环境变量或 .env 中找到 {prefix}_API_KEY / {prefix}_API_KEY_1..20")

    base_url = os.getenv(f"{prefix}_BASE_URL", default_base).strip().strip("'\"")
    default_model = os.getenv(f"{prefix}_MODEL", default_model_fallback).strip().strip("'\"")
    return keys, base_url, default_model


def load_gemini_key_pool(dotenv_path: Path | str = ".env") -> tuple[list[str], str, str]:
    """向后兼容别名：加载 Gemini API Key 池。"""
    return load_provider_key_pool("gemini", dotenv_path)


def probe_healthy_key_indices(
    model: str,
    dotenv_path: Path | str = ".env",
    reasoning_effort: str | None = None,
    provider: str = "gemini",
) -> list[int]:
    """逐一探测 Key 池，返回当前可用的 Key 下标列表（绝不打印密钥）。"""
    keys, base_url, default_model = load_provider_key_pool(provider, dotenv_path)
    target_model = model or default_model
    req_kwargs: dict[str, Any] = {
        "model": target_model,
        "messages": [{"role": "user", "content": "OK"}],
        "max_tokens": 16,
    }
    if _supports_custom_temperature(target_model):
        req_kwargs["temperature"] = 0.0
    if (
        provider.lower().strip() == "gemini"
        and reasoning_effort is not None
        and any(tag in target_model.lower() for tag in ("3-flash", "3.5-flash", "4-hydrogen", "3.8-flash"))
    ):
        req_kwargs["reasoning_effort"] = reasoning_effort

    healthy: list[int] = []
    print(f"[KeyProbe] Probing {len(keys)} {provider} keys with model={target_model} ...", flush=True)
    for idx, k in enumerate(keys):
        c = OpenAI(
            api_key=k,
            base_url=base_url,
            timeout=httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0),
            max_retries=0,
        )
        t0 = time.monotonic()
        try:
            c.chat.completions.create(**req_kwargs)
            print(f"  key#{idx}: OK ({time.monotonic() - t0:.2f}s)", flush=True)
            healthy.append(idx)
        except Exception as exc:
            print(
                f"  key#{idx}: SKIP ({time.monotonic() - t0:.2f}s) {type(exc).__name__}: {str(exc)[:100]}",
                flush=True,
            )
    return healthy


class GeminiCodeClient:
    """支持多 Key 自动轮换与指数退避重试的固定代码生成客户端。"""

    def __init__(
        self,
        model: str | None = None,
        *,
        provider: str = "gemini",
        temperature: float | None = 0.0,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        dotenv_path: Path | str = ".env",
        key_offset: int = 0,
        allowed_key_indices: list[int] | None = None,
    ) -> None:
        all_keys, base_url, default_model = load_provider_key_pool(provider, dotenv_path)
        if allowed_key_indices:
            keys = [all_keys[i] for i in allowed_key_indices if 0 <= i < len(all_keys)]
        else:
            keys = all_keys
        if not keys:
            raise RuntimeError(f"No valid {provider} API keys available after filtering.")
        self.provider = provider.lower().strip()
        self.keys = keys
        self.base_url = base_url
        self.model = model or default_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._key_idx = key_offset % len(keys)
        self._clients = [self._make_client(k) for k in self.keys]

    def _make_client(self, api_key: str) -> OpenAI:
        read_timeout = 180.0 if self.provider == "vllm" else 90.0
        return OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=20.0, read=read_timeout, write=20.0, pool=20.0),
            max_retries=0,
        )

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """调用固定代码 LLM，遇到 429/限流/超时自动切换 Key 并指数退避重试。"""
        backoffs = [3, 8, 15, 30, 45]
        total_attempts = max(len(backoffs) + 1, len(self._clients) * 2)
        last_err: Exception | None = None
        t0 = time.monotonic()

        req_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None and _supports_custom_temperature(self.model):
            req_kwargs["temperature"] = self.temperature
        if (
            self.provider == "gemini"
            and self.reasoning_effort is not None
            and any(tag in self.model.lower() for tag in ("3-flash", "3.5-flash", "4-hydrogen", "3.8-flash"))
        ):
            req_kwargs["reasoning_effort"] = self.reasoning_effort

        for attempt in range(total_attempts):
            cur_idx = self._key_idx
            client = self._clients[cur_idx]
            try:
                resp = client.chat.completions.create(**req_kwargs)
                dt = round(time.monotonic() - t0, 2)
                txt = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                p_toks = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
                c_toks = int(usage.completion_tokens) if usage and usage.completion_tokens else 0
                return {
                    "text": txt,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "seconds": dt,
                    "key_index": cur_idx,
                }
            except Exception as exc:
                last_err = exc
                if attempt >= total_attempts - 1:
                    raise
                try:
                    self._clients[cur_idx].close()
                except Exception:
                    pass
                self._clients[cur_idx] = self._make_client(self.keys[cur_idx])
                self._key_idx = (cur_idx + 1) % len(self._clients)
                wait_s = backoffs[min(attempt, len(backoffs) - 1)]
                print(
                    f"  [LLM Retry {attempt + 1}/{total_attempts}] key#{cur_idx} "
                    f"{type(exc).__name__}: {str(exc)[:100]} -> switch to key#{self._key_idx} & sleep {wait_s}s",
                    flush=True,
                )
                time.sleep(wait_s)

        assert last_err is not None
        raise last_err


LLMCodeClient = GeminiCodeClient
