"""Heterogeneous semantic verification backends & local cross-lingual NLI scorer.

Provides two decoupled neural building blocks for Work Point 2:
1. LocalCrossLingualNLI: Local mDeBERTa-v3-base-mnli-xnli discriminative NLI encoder
   producing calibrated 3-class probabilities (entailment, neutral, contradiction),
   predictive entropy H(p), and top-2 margin without any external API call.
2. HeterogeneousLLMBackend: OpenAI-compatible structured JSON semantic verifier
   (defaulting to Google Gemini `gemini-3.5-flash-lite` via VERIFIER_* env vars,
   completely heterogeneous from Work Point 1's DeepSeek generator) with strict
   token/latency tracking, retry handling, and zero-PII minimal-payload guardrails.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NLI_MODEL_DIR = PROJECT_ROOT / "models" / "mDeBERTa-v3-base-mnli-xnli"


def _load_dotenv_into_os() -> None:
    """Load key=value entries from project .env without overriding already-set env vars."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k and k not in os.environ:
                os.environ[k] = v
    except OSError:
        pass


@dataclass
class NLIScore:
    """Calibrated 3-class NLI probability distribution and uncertainty metrics."""

    p_entailment: float
    p_neutral: float
    p_contradiction: float
    entropy: float
    margin: float
    predicted_label: str
    latency_ms: float
    available: bool = True


class LocalCrossLingualNLI:
    """Local mDeBERTa-v3 cross-lingual NLI scorer (EN PubMed <-> CN Claim, CN <-> CN)."""

    def __init__(self, model_dir: Path | str = DEFAULT_NLI_MODEL_DIR, device: str | None = None) -> None:
        self.model_dir = Path(model_dir)
        self._requested_device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._label_idx: dict[str, int] = {}
        self._load_attempted: bool = False
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self.calls: int = 0
        self.total_latency_ms: float = 0.0

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        if not (self.model_dir / "config.json").exists():
            self._load_error = f"Local NLI model not found at {self.model_dir}"
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if self._requested_device:
                self._device = self._requested_device
            else:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_dir), local_files_only=True
            ).to(self._device)
            self._model.eval()

            id2label = getattr(self._model.config, "id2label", {}) or {}
            for idx, lbl in id2label.items():
                low = str(lbl).lower()
                if "entail" in low:
                    self._label_idx["entailment"] = int(idx)
                elif "contra" in low:
                    self._label_idx["contradiction"] = int(idx)
                elif "neut" in low:
                    self._label_idx["neutral"] = int(idx)
            # Standard fallback order for mDeBERTa-v3-mnli-xnli: {0: entailment, 1: neutral, 2: contradiction}
            self._label_idx.setdefault("entailment", 0)
            self._label_idx.setdefault("neutral", 1)
            self._label_idx.setdefault("contradiction", 2)
        except Exception as exc:  # pragma: no cover - graceful offline fallback
            self._model = None
            self._load_error = f"{type(exc).__name__}: {exc}"

    def score_pair(self, premise: str, hypothesis: str, max_length: int = 512) -> NLIScore:
        """Compute calibrated 3-class probabilities, normalized entropy [0,1], and top-2 margin."""
        scores = self.score_batch([(premise, hypothesis)], max_length=max_length)
        return scores[0]

    def score_batch(self, pairs: list[tuple[str, str]], max_length: int = 512) -> list[NLIScore]:
        if not pairs:
            return []
        self._ensure_loaded()
        if self._model is None:
            return [
                NLIScore(
                    p_entailment=1.0 / 3.0,
                    p_neutral=1.0 / 3.0,
                    p_contradiction=1.0 / 3.0,
                    entropy=1.0,
                    margin=0.0,
                    predicted_label="neutral",
                    latency_ms=0.0,
                    available=False,
                )
                for _ in pairs
            ]

        import torch

        t0 = time.perf_counter()
        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        with self._lock:
            enc = self._tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self._device)

            with torch.no_grad():
                logits = self._model(**enc).logits
                probs_batch = torch.softmax(logits, dim=-1).detach().cpu().tolist()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = dt_ms / max(len(pairs), 1)
        with self._lock:
            self.calls += len(pairs)
            self.total_latency_ms += dt_ms

        idx_e = self._label_idx["entailment"]
        idx_n = self._label_idx["neutral"]
        idx_c = self._label_idx["contradiction"]
        log3 = math.log(3.0)

        out: list[NLIScore] = []
        for probs in probs_batch:
            pe = float(probs[idx_e])
            pn = float(probs[idx_n])
            pc = float(probs[idx_c])
            # Normalized Shannon entropy in [0, 1]
            ent = -sum(p * math.log(max(p, 1e-12)) for p in (pe, pn, pc)) / log3
            ranked = sorted(
                [("entailment", pe), ("neutral", pn), ("contradiction", pc)],
                key=lambda x: x[1],
                reverse=True,
            )
            margin = ranked[0][1] - ranked[1][1]
            out.append(
                NLIScore(
                    p_entailment=round(pe, 5),
                    p_neutral=round(pn, 5),
                    p_contradiction=round(pc, 5),
                    entropy=round(max(0.0, min(1.0, ent)), 5),
                    margin=round(max(0.0, margin), 5),
                    predicted_label=ranked[0][0],
                    latency_ms=round(per_item_ms, 2),
                    available=True,
                )
            )
        return out


# Singleton cache to avoid reloading ~1GB transformer weights repeatedly
_GLOBAL_NLI_CACHE: dict[str, LocalCrossLingualNLI] = {}


def get_shared_nli(model_dir: Path | str = DEFAULT_NLI_MODEL_DIR) -> LocalCrossLingualNLI:
    key = str(Path(model_dir).resolve())
    if key not in _GLOBAL_NLI_CACHE:
        _GLOBAL_NLI_CACHE[key] = LocalCrossLingualNLI(model_dir=model_dir)
    return _GLOBAL_NLI_CACHE[key]


class HeterogeneousLLMBackend:
    """OpenAI-compatible structured JSON verifier backend (default: Gemini 3.5 Flash-Lite).

    Deliberately decoupled from Work Point 1's DeepSeek generator to mitigate
    same-model self-preference bias, while supporting seamless swapping to any
    OpenAI-compatible provider (Gemini / Qwen / GLM / DeepSeek / local Ollama).
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 45.0,
        max_retries: int = 5,
        max_concurrency: int = 2,
        min_interval_sec: float = 0.55,
        provider_tag: str = "heterogeneous_cloud",
    ) -> None:
        endpoint = urlparse(base_url)
        loopback = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
        if (
            not endpoint.hostname
            or endpoint.username is not None
            or not (endpoint.scheme == "https" or (endpoint.scheme == "http" and loopback))
        ):
            raise ValueError("base_url must be HTTPS or HTTP on loopback without embedded credentials")
        if not api_key.strip() or not model.strip():
            raise ValueError("non-empty api_key and model are required")

        self._api_key = api_key.strip()
        self.base_url = base_url.strip()
        self.model = model.strip()
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.min_interval_sec = float(min_interval_sec)
        self.provider_tag = provider_tag
        self._client = self._make_client()
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))
        self._last_call_ts: float = 0.0

        # Telemetry
        self.calls: int = 0
        self.failures: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.total_latency_sec: float = 0.0

    def _make_client(self) -> Any:
        from openai import OpenAI

        return OpenAI(
            api_key=self._api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )

    @classmethod
    def from_env(cls, *, profile: str = "verifier") -> "HeterogeneousLLMBackend | None":
        """Build backend from `.env` or environment variables.

        Profiles:
            - "verifier" (default): VERIFIER_API_KEY / VERIFIER_BASE_URL / VERIFIER_MODEL (Gemini)
            - "deepseek": DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL (for same-model bias baseline)
            - "ollama": local Ollama loopback OpenAI-compatible server
        """
        _load_dotenv_into_os()
        if profile == "verifier":
            api_key = os.getenv("VERIFIER_API_KEY", "").strip()
            base_url = os.getenv("VERIFIER_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/").strip()
            model = os.getenv("VERIFIER_MODEL", "gemini-3.5-flash-lite").strip()
            if not api_key:
                return None
            return cls(
                api_key=api_key,
                base_url=base_url,
                model=model,
                provider_tag="gemini_heterogeneous",
            )
        if profile == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
            # Explicitly default to fast non-thinking JSON model `deepseek-chat` for judge baseline
            model = os.getenv("DEEPSEEK_JUDGE_MODEL", "deepseek-chat").strip()
            if not api_key:
                return None
            return cls(
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout=60.0,
                max_retries=2,
                max_concurrency=4,
                min_interval_sec=0.1,
                provider_tag="deepseek_same_family",
            )
        if profile == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").strip()
            model = os.getenv("OLLAMA_VERIFIER_MODEL", "qwen2.5:7b").strip()
            return cls(
                api_key="ollama-local",
                base_url=base_url,
                model=model,
                timeout=90.0,
                provider_tag="ollama_local",
            )
        raise ValueError(f"Unknown semantic backend profile: {profile}")

    def call_json(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any] | str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> dict[str, Any] | None:
        """Invoke the semantic backend expecting a strict JSON object; returns None on unrecoverable failure."""
        user_content = (
            user_payload
            if isinstance(user_payload, str)
            else json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
        )
        # Guardrail against accidentally uploading oversized raw data
        if len(user_content) > 36000:
            user_content = user_content[:36000]

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with self._sem:
                    with self._lock:
                        now = time.perf_counter()
                        wait = self.min_interval_sec - (now - self._last_call_ts)
                        if wait > 0:
                            time.sleep(wait)
                        self._last_call_ts = time.perf_counter()
                        self.calls += 1
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                    )
                dt = time.perf_counter() - t0
                usage = getattr(resp, "usage", None)
                with self._lock:
                    self.total_latency_sec += dt
                    if usage is not None:
                        self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                        self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)

                raw_text = (resp.choices[0].message.content or "").strip()
                parsed = _extract_json_object(raw_text)
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError("Semantic backend did not return a JSON object")
            except Exception as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                err_str = str(exc)
                if status in (401, 402, 403, 404) or "GenerateRequestsPerDay" in err_str or "per day" in err_str.lower():
                    with self._lock:
                        self.failures += 1
                    return None
                if attempt < self.max_retries:
                    if "EOF" in err_str or "Connect" in type(exc).__name__:
                        self._client = self._make_client()
                    backoff = (4.0 * (2**attempt)) if (status == 429 or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str) else (1.5 * (attempt + 1))
                    time.sleep(min(30.0, backoff))
                else:
                    with self._lock:
                        self.failures += 1
        _ = last_err
        return None

    def usage_dict(self) -> dict[str, Any]:
        return {
            "provider_tag": self.provider_tag,
            "model": self.model,
            "calls": self.calls,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_sec": round(self.total_latency_sec, 3),
        }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object even if wrapped in markdown code fences."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None
    return None
