"""Unified OpenAI-compatible LLM client (DeepSeek API default, zero-code-change local vLLM/Ollama switch)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type, TypeVar

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)


def load_dotenv_file(env_path: str | Path | None = None) -> None:
    """Load KEY=VALUE pairs from local .env without overriding already-set env vars."""
    path = Path(env_path) if env_path else Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


@dataclass
class LLMCallMetric:
    agent_name: str
    model: str
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _extract_json_block(text: str) -> str:
    """Robustly extract a JSON object string from LLM output (handles markdown fences)."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        return m.group(1)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s


class UnifiedLLMClient:
    """OpenAI-compatible structured JSON client targeting DeepSeek API or local vLLM/Ollama."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        timeout_sec: float = 180.0,
        disable_thinking: bool = True,
    ) -> None:
        load_dotenv_file()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.disable_thinking = disable_thinking
        self.metrics: list[LLMCallMetric] = []

        if not self.api_key:
            raise ValueError("Missing DEEPSEEK_API_KEY in environment or .env file.")

        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_sec)

    def call_json(
        self,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        max_retries: int = 2,
        temperature: float | None = None,
    ) -> T:
        """Invoke LLM with JSON mode and validate output strictly against a Pydantic schema."""
        schema_str = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n\n"
            "【严格输出格式要求】\n"
            "你必须且只能返回一个合法的 JSON 对象（不要输出任何额外说明文字或 Markdown 标题，字符串内部引号请使用中文弯引号“”或正确转义），"
            "该 JSON 必须严格符合以下 JSON Schema：\n"
            f"{schema_str}"
        )

        last_err: Exception | None = None
        messages: list[dict[str, str]] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ]

        schema_attempts = 0
        net_attempts = 0
        max_net_retries = 4
        while True:
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature if temperature is None else temperature,
                    "max_tokens": self.max_tokens,
                    "response_format": {"type": "json_object"},
                }
                if self.disable_thinking:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = self._client.chat.completions.create(**kwargs)
                dt = time.perf_counter() - t0
                choice = resp.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    raise ValueError(f"Empty content from model (finish_reason={choice.finish_reason})")
                usage = resp.usage
                self.metrics.append(
                    LLMCallMetric(
                        agent_name=agent_name,
                        model=self.model,
                        latency_sec=round(dt, 3),
                        prompt_tokens=int(usage.prompt_tokens) if usage else 0,
                        completion_tokens=int(usage.completion_tokens) if usage else 0,
                        total_tokens=int(usage.total_tokens) if usage else 0,
                    )
                )
                cleaned = _extract_json_block(content)
                data = json.loads(cleaned)
                return response_model.model_validate(data)
            except APIStatusError as exc:
                if exc.status_code in (401, 402, 403):
                    raise RuntimeError(f"Agent '{agent_name}' aborted on HTTP {exc.status_code}: {exc}") from exc
                last_err = exc
                net_attempts += 1
                if net_attempts <= max_net_retries:
                    time.sleep(min(12.0, 2.0 * net_attempts))
                    continue
                raise RuntimeError(f"Agent '{agent_name}' HTTP {exc.status_code} after {net_attempts} attempts: {last_err}") from exc
            except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
                last_err = exc
                net_attempts += 1
                if net_attempts <= max_net_retries:
                    # Reset underlying httpx pool on transient TLS/connection EOF
                    self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_sec)
                    time.sleep(min(12.0, 2.0 * net_attempts))
                    continue
                raise RuntimeError(f"Agent '{agent_name}' network error after {net_attempts} attempts: {last_err}") from exc
            except Exception as exc:
                last_err = exc
                schema_attempts += 1
                if schema_attempts <= max_retries:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"上一次输出的 JSON 校验失败（错误: {str(exc)[:300]}）。请修正并仅返回严格符合 Schema 的完整 JSON 对象。",
                        }
                    )
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Agent '{agent_name}' failed after {schema_attempts} attempts: {last_err}") from exc

    def call_with_tools(
        self,
        agent_name: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Single native OpenAI/DeepSeek function-calling turn returning normalized assistant content + tool_calls."""
        net_attempts = 0
        max_net_retries = 4
        while True:
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "temperature": self.temperature if temperature is None else temperature,
                    "max_tokens": max_tokens or min(self.max_tokens, 4096),
                }
                if self.disable_thinking:
                    kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                resp = self._client.chat.completions.create(**kwargs)
                dt = time.perf_counter() - t0
                choice = resp.choices[0]
                msg = choice.message
                usage = resp.usage
                self.metrics.append(
                    LLMCallMetric(
                        agent_name=agent_name,
                        model=self.model,
                        latency_sec=round(dt, 3),
                        prompt_tokens=int(usage.prompt_tokens) if usage else 0,
                        completion_tokens=int(usage.completion_tokens) if usage else 0,
                        total_tokens=int(usage.total_tokens) if usage else 0,
                    )
                )
                raw_tcs = getattr(msg, "tool_calls", None) or []
                norm_tcs: list[dict[str, Any]] = []
                for tc in raw_tcs:
                    fn = getattr(tc, "function", None)
                    arg_str = getattr(fn, "arguments", "{}") if fn else "{}"
                    try:
                        parsed_args = json.loads(arg_str) if isinstance(arg_str, str) else dict(arg_str or {})
                    except Exception:
                        parsed_args = {}
                    norm_tcs.append(
                        {
                            "id": str(getattr(tc, "id", f"call_{len(norm_tcs)+1}")),
                            "type": "function",
                            "function": {
                                "name": str(getattr(fn, "name", "") if fn else ""),
                                "arguments": arg_str if isinstance(arg_str, str) else json.dumps(parsed_args, ensure_ascii=False),
                            },
                            "parsed_arguments": parsed_args if isinstance(parsed_args, dict) else {},
                        }
                    )
                return {
                    "content": msg.content or "",
                    "tool_calls": norm_tcs,
                    "finish_reason": str(getattr(choice, "finish_reason", "")),
                    "latency_sec": round(dt, 3),
                }
            except APIStatusError as exc:
                if exc.status_code in (401, 402, 403):
                    raise RuntimeError(f"Agent '{agent_name}' aborted on HTTP {exc.status_code}: {exc}") from exc
                net_attempts += 1
                if net_attempts <= max_net_retries:
                    time.sleep(min(12.0, 2.0 * net_attempts))
                    continue
                raise RuntimeError(f"Agent '{agent_name}' HTTP {exc.status_code} after {net_attempts} attempts: {exc}") from exc
            except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
                net_attempts += 1
                if net_attempts <= max_net_retries:
                    self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout_sec)
                    time.sleep(min(12.0, 2.0 * net_attempts))
                    continue
                raise RuntimeError(f"Agent '{agent_name}' network error after {net_attempts} attempts: {exc}") from exc

    def get_usage_summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "n_calls": len(self.metrics),
            "total_latency_sec": round(sum(m.latency_sec for m in self.metrics), 3),
            "total_prompt_tokens": sum(m.prompt_tokens for m in self.metrics),
            "total_completion_tokens": sum(m.completion_tokens for m in self.metrics),
            "total_tokens": sum(m.total_tokens for m in self.metrics),
            "per_agent": [
                {
                    "agent": m.agent_name,
                    "latency_sec": m.latency_sec,
                    "total_tokens": m.total_tokens,
                }
                for m in self.metrics
            ],
        }
