from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            values[key] = value
    return values


def _project_env_values(env_file: str | None = None) -> dict[str, str]:
    if env_file:
        return _load_env_file(Path(env_file))

    project_root = Path(__file__).resolve().parent.parent
    return _load_env_file(project_root / ".env")


def _resolve_env(name: str, dotenv_values: dict[str, str], default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None and value != "":
        return value
    value = dotenv_values.get(name)
    if value is not None and value != "":
        return value
    return default


def _get_bool(name: str, default: bool, dotenv_values: dict[str, str] | None = None) -> bool:
    raw = os.getenv(name)
    if raw is None and dotenv_values is not None:
        raw = dotenv_values.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, dotenv_values: dict[str, str] | None = None) -> int | None:
    raw = os.getenv(name)
    if raw is None and dotenv_values is not None:
        raw = dotenv_values.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw)


@dataclass(frozen=True)
class XAIConfig:
    api_key: str | None
    model: str | None
    base_url: str
    prompt_style: str = "baseline"
    max_memories: int = 4
    temperature: float = 0.2
    timeout_seconds: float = 60.0
    live_mode: bool = False
    conversation_id: str | None = None
    use_previous_response_id: bool = False
    max_live_decisions: int | None = None
    max_history_lines: int = 6
    max_output_tokens: int = 200
    request_retries: int = 1
    retry_backoff_seconds: float = 1.0

    @property
    def live_ready(self) -> bool:
        return bool(self.api_key and self.model)

    def require_live_ready(self) -> None:
        if not self.live_mode:
            raise ValueError("Live mode is disabled. Pass --live to enable xAI API calls.")
        if not self.api_key:
            raise ValueError("XAI_API_KEY is not set.")
        if not self.model:
            raise ValueError("XAI_MODEL is not set. Pass --model or set XAI_MODEL.")

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        prompt_style: str = "baseline",
        max_memories: int = 4,
        temperature: float = 0.2,
        timeout_seconds: float = 60.0,
        live_mode: bool = False,
        conversation_id: str | None = None,
        use_previous_response_id: bool | None = None,
        max_live_decisions: int | None = None,
        max_history_lines: int = 6,
        max_output_tokens: int = 200,
        request_retries: int = 1,
        retry_backoff_seconds: float = 1.0,
        env_file: str | None = None,
    ) -> "XAIConfig":
        dotenv_values = _project_env_values(env_file)
        return cls(
            api_key=_resolve_env("XAI_API_KEY", dotenv_values),
            model=model or _resolve_env("XAI_MODEL", dotenv_values),
            base_url=_resolve_env("XAI_BASE_URL", dotenv_values, "https://api.x.ai/v1") or "https://api.x.ai/v1",
            prompt_style=prompt_style,
            max_memories=max_memories,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            live_mode=live_mode,
            conversation_id=conversation_id or _resolve_env("XAI_CONVERSATION_ID", dotenv_values),
            use_previous_response_id=(
                _get_bool("XAI_USE_PREVIOUS_RESPONSE_ID", False, dotenv_values)
                if use_previous_response_id is None
                else use_previous_response_id
            ),
            max_live_decisions=(
                _get_int("XAI_MAX_LIVE_DECISIONS", dotenv_values)
                if max_live_decisions is None
                else max_live_decisions
            ),
            max_history_lines=max_history_lines,
            max_output_tokens=max_output_tokens,
            request_retries=request_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
