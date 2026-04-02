from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass

from poker_agent_v2.enums import Action


@dataclass(frozen=True)
class MemoryExample:
    memory_id: str
    street: str
    pot_bucket: str
    call_bucket: str
    board_size: int
    chosen_action: str
    outcome_bb: float
    summary: str
    source: str = "history"
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "MemoryExample":
        return cls(
            memory_id=str(payload["memory_id"]),
            street=str(payload["street"]),
            pot_bucket=str(payload["pot_bucket"]),
            call_bucket=str(payload["call_bucket"]),
            board_size=int(payload["board_size"]),
            chosen_action=str(payload["chosen_action"]),
            outcome_bb=float(payload["outcome_bb"]),
            summary=str(payload["summary"]),
            source=str(payload.get("source", "history")),
            tags=tuple(payload.get("tags", ())),
        )


@dataclass(frozen=True)
class ModelResponse:
    text: str
    response_id: str | None = None
    transport: str = "responses"
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class ParsedDecisionResponse:
    action: Action
    confidence: float | None = None
    rationale: str | None = None
    parse_mode: str = "text"
    raw_action_text: str | None = None

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass
class GrokDecisionLog:
    hand_number: int
    street: str
    opponent_name: str
    live_mode: bool
    prompt_style: str
    strategy_key: str | None
    memory_selection_mode: str
    legal_actions: list[str]
    chosen_action: str
    parsed_action: str | None
    used_fallback: bool
    fallback_reason: str
    fallback_policy: str
    amount_to_call: int
    pot: int
    hole_cards: list[str]
    community_cards: list[str]
    fallback_action_source: str | None = None
    opponent_summary_text: str = ""
    retrieved_memory_ids: list[str] = field(default_factory=list)
    prompt_text: str = ""
    raw_response: str | None = None
    response_action_text: str | None = None
    response_confidence: float | None = None
    response_rationale: str | None = None
    parse_mode: str | None = None
    api_response_id: str | None = None
    api_transport: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    live_decision_index: int | None = None
    final_outcome_bb: float | None = None

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass
class StrategySelectionLog:
    hand_number: int
    opponent_name: str
    bandit_context: str
    strategy_key: str
    prompt_style: str
    memory_selection_mode: str
    fallback_policy: str
    selection_count_before: int
    average_reward_before: float
    reward_bb: float | None = None
    selection_count_after: int | None = None
    average_reward_after: float | None = None

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


def _serialize_value(value):
    if isinstance(value, dict):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    if is_dataclass(value):
        return _serialize_value(asdict(value))
    return value
