"""ragi/chat/openai -- OpenAI-compatible ChatClient (single-turn completion).

Satisfies the :class:`ChatClient` Protocol via the inlined :class:`HttpTransport`
(``POST /chat/completions``). Works against OpenAI or any OpenAI-compatible gateway
(``base_url`` override, e.g. a local vLLM/LiteLLM/Koboi gateway). Used by Mode B eval
(faithfulness judge + answer generation) -- raises the ``LLM*`` hierarchy on transport
errors; callers (the runner / scorers) catch and fail-soft.
"""

from __future__ import annotations

import logging
import os

from ragi._internal.http import BearerAuth, HttpTransport
from ragi.errors import ConfigError
from ragi.fallback import fallback

_logger = logging.getLogger(__name__)


class OpenAIChatClient:
    """OpenAI-compatible chat client (``ChatClient`` Protocol)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.0,
    ):
        self._model = model
        self._temperature = temperature
        self._transport = HttpTransport(base_url or "https://api.openai.com/v1", BearerAuth(api_key), timeout=timeout)

    async def complete(self, messages: list[dict]) -> str:
        data = await self._transport.post(
            "/chat/completions",
            {"model": self._model, "messages": messages, "temperature": self._temperature},
        )
        choices = data.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("message") or {}).get("content") or ""

    async def close(self) -> None:
        await self._transport.close()


def build_chat_client(conf: dict | None) -> OpenAIChatClient | None:
    """Build the chat client used by ``query_rewrite`` / ``hyde`` from the ``chat:`` config section.

    The API key is read from the environment variable named by ``api_key_env`` (default
    ``OPENAI_API_KEY``), never from the config file. Returns ``None`` when the section is absent, or
    (with a warning) when the key is unset, so the pipeline degrades; ``ragi.strict`` raises instead.
    """
    if not isinstance(conf, dict):
        return None
    provider = str(conf.get("provider") or "openai").lower()
    if provider != "openai":
        raise ConfigError(f"Unknown chat provider {provider!r}. Available: openai (any OpenAI-compatible base_url).")
    key_env = conf.get("api_key_env") or "OPENAI_API_KEY"
    api_key = os.environ.get(key_env, "")
    if not api_key:
        fallback(_logger, "chat: environment variable %s is not set; continuing without it", key_env)
        return None
    options = {k: conf[k] for k in ("model", "timeout") if conf.get(k) is not None}
    return OpenAIChatClient(
        api_key, base_url=conf.get("base_url") or os.environ.get("OPENAI_BASE_URL") or None, **options
    )
