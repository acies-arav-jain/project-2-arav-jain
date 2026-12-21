"""A small LLM client wrapper: timeouts, retries, token logging and a disk cache.

The cache stops repeated experiments from re-billing the same prompt while you
develop. Turn it off (use_cache=False) when you measure latency or variation.
Uses the Anthropic SDK; to use another provider, change only `_call_provider`.
"""

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from app.config import get_settings

log = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float = 0.0
    cached: bool = False


def cache_key(**request: object) -> str:
    """Stable hash of everything that changes the model's answer."""
    raw = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _call_provider(request: dict, settings) -> LLMResult:
    import anthropic  # imported here so tests and offline work don't need the SDK set up

    client = anthropic.Anthropic(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url="https://openrouter.ai/api",
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    kwargs = {
        "model": request["model"],
        "max_tokens": request["max_tokens"],
        "messages": [{"role": "user", "content": request["prompt"]}],
    }
    if request["system"]:
        kwargs["system"] = request["system"]

    response = client.messages.create(**kwargs)
    text = "".join(block.text for block in response.content if block.type == "text")
    return LLMResult(
        text=text,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


def complete(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 512,
    use_cache: bool = True,
) -> LLMResult:
    settings = get_settings()
    if (
        settings.llm_api_key is None
        or not settings.llm_api_key.get_secret_value()
        or not settings.llm_model
    ):
        raise RuntimeError("Set LLM_API_KEY and LLM_MODEL in your .env file.")

    request = {
        "model": settings.llm_model,
        "system": system,
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    path = Path(settings.llm_cache_dir) / f"{cache_key(**request)}.json"
    if use_cache and path.exists():
        return LLMResult(**json.loads(path.read_text()), cached=True)

    start = time.perf_counter()
    result = _call_provider(request, settings)
    result.latency_s = time.perf_counter() - start
    log.info(
        "llm_call model=%s in=%d out=%d latency=%.2fs",
        settings.llm_model,
        result.input_tokens,
        result.output_tokens,
        result.latency_s,
    )

    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        stored = {k: v for k, v in asdict(result).items() if k not in ("latency_s", "cached")}
        path.write_text(json.dumps(stored))
    return result
