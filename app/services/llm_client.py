
import json
import os
import re
import threading
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Optional, Iterator, Any

import httpx
from dotenv import load_dotenv
from groq import Groq
from groq import APIError, APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError


load_dotenv()

_client = None
_client_lock = threading.Lock()
_request_lock = threading.Lock()

SAFE_RATE_LIMIT_HEADERS = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "x-request-id",
)

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|hrs?|hours?|mins?|minutes?|secs?|seconds?|h|m|s)", re.IGNORECASE)
_TRY_AGAIN_RE = re.compile(r"try again in\s+([0-9hms.\s]+?)(?:\.|\s+Need|\s+Visit|\s*$)", re.IGNORECASE)
_GSK_KEY_RE = re.compile(r"gsk_[A-Za-z0-9_-]{8,}")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE)


def redact_secrets(text: Any) -> str:
    """Remove API keys and bearer tokens from error messages and logs."""
    if text is None:
        return ""
    value = str(text)
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        value = value.replace(api_key, "[REDACTED]")
    value = _GSK_KEY_RE.sub("[REDACTED_KEY]", value)
    value = _BEARER_RE.sub(r"\1[REDACTED]", value)
    return value


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def parse_duration_seconds(raw_value: Optional[str]) -> Optional[float]:
    """Parse numeric seconds, HTTP-date, or Groq duration strings like '2m59.56s'."""
    if raw_value is None:
        return None
    value = str(raw_value).strip()
    if not value:
        return None

    # Plain numeric seconds
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    # Groq compound duration e.g. '1h2m3.4s', '7.66s', '500ms'
    parts = list(_DURATION_PART_RE.finditer(value))
    if parts:
        total = 0.0
        consumed = "".join(p.group(0) for p in parts)
        if re.sub(r"\s+", "", consumed).lower() == re.sub(r"\s+", "", value).lower():
            for match in parts:
                amount = float(match.group(1))
                unit = match.group(2).lower()
                if unit == "ms":
                    total += amount / 1000.0
                elif unit.startswith("h"):
                    total += amount * 3600.0
                elif unit.startswith("m"):
                    total += amount * 60.0
                else:
                    total += amount
            return max(0.0, round(total, 3))

    # HTTP-date Retry-After format
    try:
        retry_dt = parsedate_to_datetime(value)
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        delta = (retry_dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, round(delta, 3))
    except (TypeError, ValueError, IndexError):
        return None


def extract_rate_limit_headers(exc: Any) -> dict[str, str]:
    """Extract only safe rate-limit and request metadata headers."""
    response = getattr(exc, "response", None)
    raw_headers = getattr(response, "headers", None)
    if not raw_headers:
        return {}

    extracted: dict[str, str] = {}
    for key, val in raw_headers.items():
        lower_key = str(key).lower()
        if lower_key in SAFE_RATE_LIMIT_HEADERS or lower_key.startswith("x-ratelimit-"):
            extracted[lower_key] = redact_secrets(val)
    return extracted


def _extract_provider_message(exc: Any) -> str:
    """Extract a redacted message from Groq API exception/body."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return redact_secrets(err["message"])
        if body.get("message"):
            return redact_secrets(body["message"])
    return redact_secrets(exc)


def _extract_provider_code(exc: Any) -> Optional[str]:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("code"):
            return redact_secrets(err["code"])
        if body.get("code"):
            return redact_secrets(body["code"])
    return None


def classify_rate_limit(
    provider_message: str,
    headers: dict[str, str],
) -> tuple[str, bool]:
    """
    Identify rate-limit bucket (RPM, TPM, RPD, TPD, UNKNOWN) and whether a
    daily quota is exhausted.
    """
    text = (provider_message or "").lower()

    if "tokens per day" in text or "(tpd)" in text or re.search(r"\btpd\b", text):
        return "TPD", True
    if "requests per day" in text or "(rpd)" in text or re.search(r"\brpd\b", text):
        return "RPD", True
    if "tokens per minute" in text or "(tpm)" in text or re.search(r"\btpm\b", text):
        return "TPM", False
    if "requests per minute" in text or "(rpm)" in text or re.search(r"\brpm\b", text):
        return "RPM", False

    rem_req = headers.get("x-ratelimit-remaining-requests")
    rem_tok = headers.get("x-ratelimit-remaining-tokens")
    reset_req_s = parse_duration_seconds(headers.get("x-ratelimit-reset-requests"))
    reset_tok_s = parse_duration_seconds(headers.get("x-ratelimit-reset-tokens"))

    if rem_req is not None and rem_req.strip() == "0":
        if reset_req_s is not None and reset_req_s >= 3600:
            return "RPD", True
        return "RPM", False

    if rem_tok is not None and rem_tok.strip() == "0":
        if reset_tok_s is not None and reset_tok_s >= 3600:
            return "TPD", True
        return "TPM", False

    if "per day" in text or "daily" in text or "quota" in text and "day" in text:
        return "UNKNOWN", True

    return "UNKNOWN", False


def extract_retry_wait_seconds(
    provider_message: str,
    headers: dict[str, str],
    rate_limit_type: str,
) -> Optional[float]:
    """Determine recommended wait time from Retry-After, reset headers, or message."""
    retry_after = parse_duration_seconds(headers.get("retry-after"))
    if retry_after is not None:
        return retry_after

    if rate_limit_type in ("RPM", "RPD"):
        reset_req = parse_duration_seconds(headers.get("x-ratelimit-reset-requests"))
        if reset_req is not None:
            return reset_req

    if rate_limit_type in ("TPM", "TPD"):
        reset_tok = parse_duration_seconds(headers.get("x-ratelimit-reset-tokens"))
        if reset_tok is not None:
            return reset_tok

    # Check reset headers if type was unknown.
    candidates = [
        parse_duration_seconds(headers.get("x-ratelimit-reset-requests")),
        parse_duration_seconds(headers.get("x-ratelimit-reset-tokens")),
    ]
    valid_candidates = [c for c in candidates if c is not None]
    if valid_candidates:
        return max(valid_candidates)

    # Parse Groq's "Please try again in 2m59.56s." text fallback.
    match = _TRY_AGAIN_RE.search(provider_message or "")
    if match:
        parsed = parse_duration_seconds(match.group(1))
        if parsed is not None:
            return parsed

    return None


# ==================================================
# PROVIDER CONFIGURATION HELPERS
# ==================================================

def get_primary_provider() -> str:
    return os.getenv("LLM_PROVIDER", "groq").strip().lower()


def get_fallback_provider() -> str:
    return os.getenv("LLM_FALLBACK_PROVIDER", "ollama").strip().lower()


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")


def get_ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()


def get_ollama_timeout() -> float:
    return _env_float("OLLAMA_TIMEOUT", 120.0, minimum=1.0)


def get_max_history_messages() -> int:
    return _env_int("LLM_MAX_HISTORY_MESSAGES", 10, minimum=2)


# ==================================================
# PROMPT COMPACTION HELPERS (prevents HTTP 413 / TPM overflow)
# ==================================================

_CONFIRMATION_MARKER_RE = re.compile(
    r"Confirmation reference:\s*[0-9a-fA-F-]{36}|exceeds ₹2[,0]*00|additional confirmation|second confirmation",
    re.IGNORECASE,
)


def estimate_message_tokens(messages: list[dict]) -> int:
    """Rough char-based token estimate (~4 chars/token) for prompt budgeting."""
    total_chars = sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in messages)
    return total_chars // 4


def compact_messages_for_prompt(
    messages: list[dict],
    max_history_messages: Optional[int] = None,
    max_tool_content_chars: int = 1800,
) -> list[dict]:
    """
    Reduce prompt size while preserving:
    - System prompt (first system message)
    - Latest user message
    - Messages carrying confirmation references or high-value warnings
    - Tool messages paired with kept assistant tool calls (no orphan tool messages)
    """
    if not messages:
        return []

    limit = get_max_history_messages() if max_history_messages is None else max(2, max_history_messages)

    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    # Always preserve the latest user turn and any confirmation-reference turns.
    keep_indices: set[int] = set()
    if non_system:
        # Keep the tail within the configured history limit.
        start = max(0, len(non_system) - limit)
        for idx in range(start, len(non_system)):
            keep_indices.add(idx)

        # Also preserve any earlier message containing a confirmation UUID or >2000 notice.
        for idx, msg in enumerate(non_system):
            if _CONFIRMATION_MARKER_RE.search(str(msg.get("content") or "")):
                keep_indices.add(idx)

        # Ensure the last user message is always kept.
        for idx in range(len(non_system) - 1, -1, -1):
            if non_system[idx].get("role") == "user":
                keep_indices.add(idx)
                break

    # Collect valid tool_call_ids from kept assistant messages to prevent orphans.
    kept_tool_call_ids: set[str] = set()
    for idx in keep_indices:
        msg = non_system[idx]
        if msg.get("role") == "assistant":
            for tc in (msg.get("tool_calls") or []):
                tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tc_id:
                    kept_tool_call_ids.add(str(tc_id))

    compacted: list[dict] = list(system_msgs[:1])
    for idx in sorted(keep_indices):
        msg = dict(non_system[idx])
        role = msg.get("role")
        if role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id and tc_id not in kept_tool_call_ids:
                continue
            content = str(msg.get("content") or "")
            if len(content) > max_tool_content_chars:
                msg["content"] = content[:max_tool_content_chars] + "... [truncated for brevity]"
        compacted.append(msg)

    return compacted


def _extract_json_tool_call_from_text(
    content: Optional[str],
    allowed_tool_names: set[str],
) -> Optional["_NormalizedToolCall"]:
    """
    Safe structured JSON tool-call adapter for local models that emit JSON
    inside message.content instead of native `tool_calls`.
    """
    if not content or not allowed_tool_names:
        return None
    text = content.strip()

    # Support fenced ```json { ... } ``` or raw JSON object.
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1))
    if text.startswith("{") and text.endswith("}"):
        candidates.append(text)

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        tool_name = obj.get("name") or obj.get("tool") or (
            obj.get("function", {}).get("name") if isinstance(obj.get("function"), dict) else None
        )
        if not isinstance(tool_name, str) or tool_name not in allowed_tool_names:
            continue
        raw_args = obj.get("arguments")
        if raw_args is None and "parameters" in obj:
            raw_args = obj.get("parameters")
        if raw_args is None and isinstance(obj.get("function"), dict):
            raw_args = obj["function"].get("arguments")
        if raw_args is None:
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args or "{}")
            except json.JSONDecodeError:
                continue
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            continue
        if not isinstance(parsed_args, dict):
            continue
        return _NormalizedToolCall(
            call_id="call_ollama_json_1",
            name=tool_name,
            arguments=json.dumps(parsed_args),
        )

    return None


# ==================================================
# NORMALIZED RESPONSE OBJECTS (Groq/Ollama parity)
# ==================================================

class _NormalizedFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _NormalizedToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = _NormalizedFunction(name=name, arguments=arguments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class _NormalizedMessage:
    def __init__(
        self,
        role: str = "assistant",
        content: Optional[str] = None,
        tool_calls: Optional[list[_NormalizedToolCall]] = None,
    ):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls or None

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role}
        if self.content is not None or not exclude_none:
            payload["content"] = self.content
        if self.tool_calls:
            payload["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return payload


class _NormalizedChoice:
    def __init__(self, message: _NormalizedMessage):
        self.index = 0
        self.message = message


class _NormalizedUsage:
    def __init__(self, prompt_tokens: int = 0, completion_tokens: int = 0):
        self.prompt_tokens = max(0, int(prompt_tokens or 0))
        self.completion_tokens = max(0, int(completion_tokens or 0))
        self.total_tokens = self.prompt_tokens + self.completion_tokens


class _NormalizedResponse:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        message: _NormalizedMessage,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        fallback_used: bool = False,
        fallback_reason: Optional[str] = None,
    ):
        self.provider = provider
        self.model = model
        self.choices = [_NormalizedChoice(message)]
        self.usage = _NormalizedUsage(prompt_tokens, completion_tokens)
        self.fallback_used = fallback_used
        self.fallback_reason = fallback_reason


def _convert_messages_for_ollama(messages: list[dict]) -> list[dict[str, Any]]:
    """Convert OpenAI/Groq chat messages to Ollama /api/chat format."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        item: dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}

        raw_tool_calls = msg.get("tool_calls")
        if raw_tool_calls and role == "assistant":
            ollama_tcs = []
            for tc in raw_tool_calls:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args or "{}")
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                ollama_tcs.append({
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": parsed_args,
                    }
                })
            item["tool_calls"] = ollama_tcs

        converted.append(item)
    return converted


def parse_ollama_response(
    payload: dict[str, Any],
    *,
    model: Optional[str] = None,
    allowed_tool_names: Optional[set[str]] = None,
    fallback_used: bool = False,
    fallback_reason: Optional[str] = None,
) -> _NormalizedResponse:
    """Parse an Ollama /api/chat JSON payload into a Groq-compatible response object."""
    if not isinstance(payload, dict):
        raise LLMRequestError("Ollama returned an invalid response payload.", status_code=502)

    raw_message = payload.get("message")
    if not isinstance(raw_message, dict):
        raise LLMRequestError("Ollama response is missing the assistant message.", status_code=502)

    content = raw_message.get("content")
    raw_tool_calls = raw_message.get("tool_calls") or []
    normalized_tcs: list[_NormalizedToolCall] = []

    for idx, tc in enumerate(raw_tool_calls, start=1):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = str(fn["name"])
        if allowed_tool_names and name not in allowed_tool_names:
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args_str = args
        else:
            args_str = json.dumps(args if isinstance(args, dict) else {})
        call_id = str(tc.get("id") or f"call_ollama_{idx}")
        normalized_tcs.append(
            _NormalizedToolCall(
                call_id=call_id,
                name=name,
                arguments=args_str,
            )
        )

    # Fallback JSON tool-call adapter if local model emitted structured JSON in content.
    if not normalized_tcs and allowed_tool_names:
        adapted = _extract_json_tool_call_from_text(content, allowed_tool_names)
        if adapted is not None:
            normalized_tcs.append(adapted)
            content = None

    prompt_tokens = int(payload.get("prompt_eval_count") or 0)
    completion_tokens = int(payload.get("eval_count") or 0)
    resolved_model = str(payload.get("model") or model or get_ollama_model())

    return _NormalizedResponse(
        provider="ollama",
        model=resolved_model,
        message=_NormalizedMessage(
            role="assistant",
            content=content if content is not None else ("" if not normalized_tcs else None),
            tool_calls=normalized_tcs or None,
        ),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def _call_ollama_chat(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    temperature: float = 0.2,
    *,
    fallback_used: bool = False,
    fallback_reason: Optional[str] = None,
) -> _NormalizedResponse:
    """Send a chat request to the local Ollama /api/chat endpoint."""
    base_url = get_ollama_base_url()
    model = get_ollama_model()
    timeout = get_ollama_timeout()
    allowed_names = {
        t["function"]["name"]
        for t in (tools or [])
        if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
    } or None

    body: dict[str, Any] = {
        "model": model,
        "messages": _convert_messages_for_ollama(messages),
        "stream": False,
        "options": {"temperature": temperature},
    }
    if tools:
        body["tools"] = tools

    try:
        resp = httpx.post(
            f"{base_url}/api/chat",
            json=body,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except httpx.ConnectError as exc:
        raise LLMRequestError(
            "Local Ollama service is unavailable. Make sure Ollama is running locally.",
            status_code=503,
            provider_message=redact_secrets(exc),
        ) from None
    except httpx.TimeoutException as exc:
        raise LLMRequestError(
            "Local Ollama request timed out. Please try again shortly.",
            status_code=504,
            provider_message=redact_secrets(exc),
        ) from None
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response is not None else 502
        raw_err = exc.response.text if exc.response is not None else str(exc)
        raise LLMRequestError(
            f"Local Ollama returned an error ({status_code}).",
            status_code=status_code,
            provider_message=redact_secrets(raw_err),
        ) from None
    except (ValueError, httpx.HTTPError) as exc:
        raise LLMRequestError(
            "Local Ollama returned an unreadable response.",
            status_code=502,
            provider_message=redact_secrets(exc),
        ) from None

    return parse_ollama_response(
        payload,
        model=model,
        allowed_tool_names=allowed_names,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def _stream_ollama_chat(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    temperature: float = 0.2,
) -> Iterator[dict[str, Any]]:
    """Stream chunks from Ollama /api/chat (NDJSON)."""
    base_url = get_ollama_base_url()
    model = get_ollama_model()
    timeout = get_ollama_timeout()

    body: dict[str, Any] = {
        "model": model,
        "messages": _convert_messages_for_ollama(messages),
        "stream": True,
        "options": {"temperature": temperature},
    }
    if tools:
        body["tools"] = tools

    try:
        with httpx.stream("POST", f"{base_url}/api/chat", json=body, timeout=timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except (httpx.HTTPError, ValueError) as exc:
        raise LLMRequestError(
            "Local Ollama streaming request failed.",
            status_code=503,
            provider_message=redact_secrets(exc),
        ) from None


def extract_provider_info(response: Any) -> dict[str, Any]:
    """Return provider metadata for either a Groq or Ollama completion response."""
    provider = getattr(response, "provider", None) or "groq"
    model = getattr(response, "model", None) or (
        get_ollama_model() if provider == "ollama" else get_model()
    )
    return {
        "provider": str(provider).lower(),
        "model": str(model),
        "fallback_used": bool(getattr(response, "fallback_used", False)),
        "fallback_reason": getattr(response, "fallback_reason", None),
    }


def extract_usage(response: Any) -> dict[str, Any]:
    """Extract token usage, provider, and model name from a Groq or Ollama response."""
    info = extract_provider_info(response)
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    if total_tokens == 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens

    data: dict[str, Any] = {
        "provider": info["provider"],
        "model": info["model"],
        "fallback_used": info["fallback_used"],
        "fallback_reason": info["fallback_reason"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if info["provider"] == "ollama":
        data["api_cost_inr"] = 0.0
    return data


class LLMConfigurationError(Exception):
    """Raised when LLM configuration is missing or invalid."""
    pass


class LLMRequestError(Exception):
    """Raised when the LLM request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        provider_code: Optional[str] = None,
        provider_message: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
        attempts: int = 1,
    ):
        safe_message = redact_secrets(message)
        super().__init__(safe_message)
        self.message = safe_message
        self.status_code = status_code
        self.provider_code = redact_secrets(provider_code) if provider_code else None
        self.provider_message = redact_secrets(provider_message) if provider_message else safe_message
        self.headers = dict(headers or {})
        self.attempts = attempts

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": type(self).__name__,
            "message": self.message,
            "provider_status_code": self.status_code,
            "provider_code": self.provider_code,
            "provider_message": self.provider_message,
            "headers": self.headers,
            "attempts": self.attempts,
        }


class LLMRateLimitError(LLMRequestError):
    """Raised when Groq rate limits or quotas are hit."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = 429,
        provider_code: Optional[str] = None,
        provider_message: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
        rate_limit_type: str = "UNKNOWN",
        is_daily_quota_exhausted: bool = False,
        retry_after_seconds: Optional[float] = None,
        reset_requests: Optional[str] = None,
        reset_tokens: Optional[str] = None,
        attempts: int = 1,
    ):
        super().__init__(
            message,
            status_code=status_code,
            provider_code=provider_code,
            provider_message=provider_message,
            headers=headers,
            attempts=attempts,
        )
        self.rate_limit_type = rate_limit_type
        self.is_daily_quota_exhausted = is_daily_quota_exhausted
        self.retry_after_seconds = retry_after_seconds
        self.reset_requests = reset_requests
        self.reset_tokens = reset_tokens

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "rate_limit_type": self.rate_limit_type,
            "is_daily_quota_exhausted": self.is_daily_quota_exhausted,
            "retry_after_seconds": self.retry_after_seconds,
            "reset_requests": self.reset_requests,
            "reset_tokens": self.reset_tokens,
        })
        return data


def _build_rate_limit_error(exc: RateLimitError, attempts: int) -> LLMRateLimitError:
    headers = extract_rate_limit_headers(exc)
    provider_message = _extract_provider_message(exc)
    provider_code = _extract_provider_code(exc)
    rate_limit_type, is_daily = classify_rate_limit(provider_message, headers)
    retry_after_seconds = extract_retry_wait_seconds(
        provider_message,
        headers,
        rate_limit_type,
    )

    if is_daily:
        summary = (
            f"Groq daily quota exhausted ({rate_limit_type}). "
            f"{provider_message}"
        )
    elif rate_limit_type != "UNKNOWN":
        summary = (
            f"Groq rate limit reached ({rate_limit_type}). "
            f"{provider_message}"
        )
    else:
        summary = f"Groq rate limit reached. {provider_message}"

    return LLMRateLimitError(
        summary.strip(),
        status_code=getattr(exc, "status_code", 429),
        provider_code=provider_code,
        provider_message=provider_message,
        headers=headers,
        rate_limit_type=rate_limit_type,
        is_daily_quota_exhausted=is_daily,
        retry_after_seconds=retry_after_seconds,
        reset_requests=headers.get("x-ratelimit-reset-requests"),
        reset_tokens=headers.get("x-ratelimit-reset-tokens"),
        attempts=attempts,
    )


def _execute_groq_call(
    request: dict[str, Any],
    *,
    max_retries: Optional[int] = None,
    backoff_base_seconds: Optional[float] = None,
    max_retry_wait_seconds: Optional[float] = None,
) -> Any:
    """
    Execute a serialized Groq completion call with bounded exponential backoff
    for temporary rate limits and immediate failure on daily quota exhaustion.
    """
    client = get_llm_client()
    retries = _env_int("LLM_MAX_RETRIES", 2, minimum=0) if max_retries is None else max(0, max_retries)
    base_wait = (
        _env_float("LLM_BACKOFF_BASE_SECONDS", 2.0, minimum=0.0)
        if backoff_base_seconds is None
        else max(0.0, backoff_base_seconds)
    )
    max_wait = (
        _env_float("LLM_MAX_RETRY_WAIT_SECONDS", 30.0, minimum=0.0)
        if max_retry_wait_seconds is None
        else max(0.0, max_retry_wait_seconds)
    )

    attempt = 0
    while True:
        attempt += 1
        try:
            with _request_lock:
                return client.chat.completions.create(**request)

        except AuthenticationError as exc:
            raise LLMRequestError(
                "Groq authentication failed. Check your API key.",
                status_code=getattr(exc, "status_code", 401),
                provider_code=_extract_provider_code(exc),
                provider_message=_extract_provider_message(exc),
                headers=extract_rate_limit_headers(exc),
                attempts=attempt,
            ) from None

        except RateLimitError as exc:
            rl_error = _build_rate_limit_error(exc, attempts=attempt)

            # Never repeatedly retry when a daily quota (RPD/TPD) is exhausted.
            if rl_error.is_daily_quota_exhausted:
                raise rl_error from None

            if attempt > retries:
                raise rl_error from None

            backoff_wait = base_wait * (2 ** (attempt - 1))
            provider_wait = rl_error.retry_after_seconds

            if provider_wait is not None and provider_wait > max_wait:
                raise rl_error from None

            wait_seconds = max(backoff_wait, provider_wait or 0.0)
            wait_seconds = min(wait_seconds, max_wait)
            if wait_seconds > 0:
                time.sleep(wait_seconds)

        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMRequestError(
                f"Groq service temporarily unavailable: {redact_secrets(exc)}",
                status_code=503,
                provider_code="SERVICE_UNAVAILABLE",
                provider_message=redact_secrets(exc),
                attempts=attempt,
            ) from None

        except APIError as exc:
            status_code = getattr(exc, "status_code", None)
            provider_message = _extract_provider_message(exc)
            raise LLMRequestError(
                f"Groq API error ({status_code}): {provider_message}",
                status_code=status_code,
                provider_code=_extract_provider_code(exc),
                provider_message=provider_message,
                headers=extract_rate_limit_headers(exc),
                attempts=attempt,
            ) from None


def get_llm_client() -> Groq:
    """
    Create and return a reusable Groq client.
    """

    global _client

    if _client is not None:
        return _client

    with _client_lock:
        if _client is not None:
            return _client

        provider = os.getenv("LLM_PROVIDER", "groq").lower()
        api_key = os.getenv("GROQ_API_KEY")

        if provider != "groq":
            raise LLMConfigurationError(
                f"Unsupported LLM provider: {provider}"
            )

        if not api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is missing. Add it to your .env file."
            )

        _client = Groq(
            api_key=api_key,
            max_retries=0,
            timeout=30.0
        )

        return _client


def get_model() -> str:
    """Return the configured Groq model."""

    return os.getenv(
        "LLM_MODEL",
        "llama-3.3-70b-versatile"
    )


def _is_fallback_eligible_groq_error(exc: LLMRequestError) -> Optional[str]:
    """Return fallback reason if a Groq error should trigger Ollama fallback, else None."""
    if isinstance(exc, LLMRateLimitError):
        return exc.rate_limit_type or "RATE_LIMIT"
    if exc.status_code == 413:
        return "HTTP_413_TPM_EXCEEDED"
    msg_lower = (exc.provider_message or exc.message or "").lower()
    if "request too large" in msg_lower or "tokens per minute" in msg_lower:
        return "HTTP_413_TPM_EXCEEDED"
    if exc.status_code in (500, 502, 503, 504):
        return f"GROQ_HTTP_{exc.status_code}"
    if exc.provider_code == "SERVICE_UNAVAILABLE":
        return "GROQ_SERVICE_UNAVAILABLE"
    return None


def _tag_groq_response(response: Any) -> Any:
    for attr, val in (("provider", "groq"), ("fallback_used", False), ("fallback_reason", None)):
        if not hasattr(response, attr):
            try:
                setattr(response, attr, val)
            except (AttributeError, TypeError):
                pass
    return response


def chat_completion(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    tool_choice: str = "auto",
    temperature: float = 0.2,
    *,
    force_provider: Optional[str] = None,
    fallback_reason_override: Optional[str] = None,
) -> Any:
    """
    Send a chat completion request using the configured primary provider (Groq).

    - On HTTP 429 (RPM/TPM after bounded retries, or immediately on RPD/TPD daily
      quota exhaustion), temporary Groq unavailability (5xx/connection/timeout),
      or HTTP 413 (after one compacted prompt retry), automatically switches to
      Ollama when LLM_FALLBACK_PROVIDER=ollama.
    - Respects `force_provider` so a single agent turn stays on Ollama after
      falling back instead of flapping between providers.
    """
    primary = (force_provider or get_primary_provider()).strip().lower()
    fallback = get_fallback_provider()

    if primary == "ollama":
        return _call_ollama_chat(
            messages=messages,
            tools=tools,
            temperature=temperature,
            fallback_used=bool(fallback_reason_override),
            fallback_reason=fallback_reason_override,
        )

    request: dict[str, Any] = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }

    if tools:
        request["tools"] = tools
        request["tool_choice"] = tool_choice

    try:
        return _tag_groq_response(_execute_groq_call(request))

    except LLMRequestError as groq_err:
        reason = _is_fallback_eligible_groq_error(groq_err)
        if not reason or fallback != "ollama":
            raise

        # On HTTP 413 (prompt exceeds TPM limit), try one compacted Groq request first.
        if reason == "HTTP_413_TPM_EXCEEDED":
            compacted = compact_messages_for_prompt(
                messages,
                max_history_messages=min(6, get_max_history_messages()),
                max_tool_content_chars=900,
            )
            if estimate_message_tokens(compacted) < estimate_message_tokens(messages):
                retry_req = dict(request)
                retry_req["messages"] = compacted
                try:
                    return _tag_groq_response(_execute_groq_call(retry_req, max_retries=0))
                except LLMRequestError as retry_err:
                    retry_reason = _is_fallback_eligible_groq_error(retry_err)
                    if retry_reason:
                        reason = retry_reason
                    groq_err = retry_err

        try:
            return _call_ollama_chat(
                messages=compact_messages_for_prompt(messages),
                tools=tools,
                temperature=temperature,
                fallback_used=True,
                fallback_reason=reason,
            )
        except LLMRequestError as ollama_err:
            raise LLMRequestError(
                "Both AI services (Groq and local Ollama) are temporarily unavailable. Please try again shortly.",
                status_code=503,
                provider_code="BOTH_PROVIDERS_UNAVAILABLE",
                provider_message=redact_secrets(
                    f"Groq: {groq_err.message} | Ollama: {ollama_err.message}"
                ),
                headers=groq_err.headers,
                attempts=groq_err.attempts,
            ) from None


def stream_completion(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    tool_choice: str = "auto",
    temperature: float = 0.2,
    *,
    force_provider: Optional[str] = None,
) -> Iterator[Any]:
    """
    Stream chat completion chunks from Groq, automatically falling back to Ollama
    when Groq is rate-limited, hits HTTP 413, or is temporarily unavailable.
    """
    primary = (force_provider or get_primary_provider()).strip().lower()
    fallback = get_fallback_provider()

    if primary == "ollama":
        return _stream_ollama_chat(messages=messages, tools=tools, temperature=temperature)

    request: dict[str, Any] = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }

    if tools:
        request["tools"] = tools
        request["tool_choice"] = tool_choice

    try:
        return _execute_groq_call(request)
    except LLMRequestError as groq_err:
        reason = _is_fallback_eligible_groq_error(groq_err)
        if not reason or fallback != "ollama":
            raise
        try:
            return _stream_ollama_chat(
                messages=compact_messages_for_prompt(messages),
                tools=tools,
                temperature=temperature,
            )
        except LLMRequestError as ollama_err:
            raise LLMRequestError(
                "Both AI services (Groq and local Ollama) are temporarily unavailable. Please try again shortly.",
                status_code=503,
                provider_code="BOTH_PROVIDERS_UNAVAILABLE",
                provider_message=redact_secrets(
                    f"Groq: {groq_err.message} | Ollama: {ollama_err.message}"
                ),
                headers=groq_err.headers,
                attempts=groq_err.attempts,
            ) from None
