from __future__ import annotations

import json
from typing import Any

from poker_agent_v2.enums import Action
from poker_agent_v2.models import DecisionState

from .types import MemoryExample, ParsedDecisionResponse

SYSTEM_PROMPT_STYLES = {
    "baseline": (
        "You are a disciplined heads-up no-limit Texas Hold'em decision agent. "
        "Choose exactly one legal action. Prefer exploitative but risk-aware play. "
        "Respond with strict JSON using keys action, confidence, and rationale."
    ),
    "concise": (
        "You are a poker action selector. Use the supplied state and choose one legal action only. "
        "Respond with strict JSON."
    ),
    "exploit": (
        "You are an exploitative poker agent. Use opponent tendencies and retrieved memories to punish leaks, "
        "but never choose an illegal action. Respond with strict JSON."
    ),
}


def build_prompt_messages(
    state: DecisionState,
    *,
    opponent_name: str,
    prompt_style: str,
    retrieved_memories: list[MemoryExample],
    opponent_summary_text: str = "No opponent history available yet.",
    max_history_lines: int = 6,
) -> list[dict[str, str]]:
    style = SYSTEM_PROMPT_STYLES.get(prompt_style, SYSTEM_PROMPT_STYLES["baseline"])
    hero = next(player for player in state.players if player.seat == state.acting_seat)
    villain = next(player for player in state.players if player.seat != state.acting_seat)
    legal_actions = ", ".join(action.value for action in state.legal_actions)
    history_lines = "\n".join(f"- {line}" for line in state.history[-max_history_lines:]) or "- none"
    memory_lines = "\n".join(
        f"- [{memory.memory_id}] {memory.summary}" for memory in retrieved_memories
    ) or "- none"

    user_prompt = (
        f"Hand number: {state.hand_number}\n"
        f"Street: {state.street.value}\n"
        f"Opponent: {opponent_name}\n"
        f"Hero stack: {hero.chips}\n"
        f"Villain stack: {villain.chips}\n"
        f"Hero position: {hero.position}\n"
        f"Hole cards: {', '.join(state.hole_cards)}\n"
        f"Board: {', '.join(state.community_cards) if state.community_cards else 'none'}\n"
        f"Pot: {state.pot}\n"
        f"Amount to call: {state.amount_to_call}\n"
        f"Legal actions: {legal_actions}\n"
        f"Opponent summary: {opponent_summary_text}\n"
        f"Recent history:\n{history_lines}\n"
        f"Retrieved memories:\n{memory_lines}\n"
        "Return strict JSON with this schema:\n"
        '{"action":"fold|check_call|raise_half_pot|raise_full_pot","confidence":0.0,"rationale":"short reason"}'
    )
    return [
        {"role": "system", "content": style},
        {"role": "user", "content": user_prompt},
    ]


def _extract_json_payload(parsed_text: str) -> Any:
    try:
        payload = json.loads(parsed_text)
        return payload
    except json.JSONDecodeError:
        start = parsed_text.find("{")
        end = parsed_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(parsed_text[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _coerce_confidence(value: Any) -> float | None:
    if value is None:
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if confidence > 1.0 and confidence <= 100.0:
        confidence /= 100.0
    return max(0.0, min(1.0, confidence))


def _normalize_action_text(
    action_text: str,
    legal_actions: tuple[Action, ...] | list[Action],
) -> tuple[Action | None, str | None]:
    legal_map = {action.value: action for action in legal_actions}
    lowered = action_text.strip().lower()
    normalized = lowered.replace("-", "_").replace("/", "_").replace(" ", "_")

    if normalized in legal_map:
        return legal_map[normalized], "exact"

    synonym_map = {
        "call": Action.CHECK_CALL,
        "check": Action.CHECK_CALL,
        "check_call": Action.CHECK_CALL,
        "check_or_call": Action.CHECK_CALL,
        "call_or_check": Action.CHECK_CALL,
        "flat_call": Action.CHECK_CALL,
        "half_pot": Action.RAISE_HALF_POT,
        "raise_half": Action.RAISE_HALF_POT,
        "bet_half": Action.RAISE_HALF_POT,
        "bet_half_pot": Action.RAISE_HALF_POT,
        "small_raise": Action.RAISE_HALF_POT,
        "full_pot": Action.RAISE_FULL_POT,
        "raise_full": Action.RAISE_FULL_POT,
        "bet_pot": Action.RAISE_FULL_POT,
        "pot_sized_raise": Action.RAISE_FULL_POT,
        "large_raise": Action.RAISE_FULL_POT,
        "all_in": Action.RAISE_FULL_POT,
        "jam": Action.RAISE_FULL_POT,
    }
    if normalized in synonym_map and synonym_map[normalized] in legal_actions:
        return synonym_map[normalized], "synonym"

    for action_name, action in legal_map.items():
        if action_name in lowered:
            return action, "substring"

    phrase_map = {
        "check/call": Action.CHECK_CALL,
        "check-call": Action.CHECK_CALL,
        "check or call": Action.CHECK_CALL,
        "half pot": Action.RAISE_HALF_POT,
        "half-pot": Action.RAISE_HALF_POT,
        "raise half": Action.RAISE_HALF_POT,
        "full pot": Action.RAISE_FULL_POT,
        "full-pot": Action.RAISE_FULL_POT,
        "raise full": Action.RAISE_FULL_POT,
        "all in": Action.RAISE_FULL_POT,
    }
    for phrase, action in phrase_map.items():
        if phrase in lowered and action in legal_actions:
            return action, "phrase"

    if any(token in lowered for token in ("raise", "bet", "aggressive", "pressure")):
        for action in (Action.RAISE_HALF_POT, Action.RAISE_FULL_POT):
            if action in legal_actions:
                return action, "generic_raise"
    return None


def parse_action_response_details(
    response_text: str,
    legal_actions: tuple[Action, ...] | list[Action],
) -> ParsedDecisionResponse | None:
    parsed_text = response_text.strip()
    if not parsed_text:
        return None

    payload = _extract_json_payload(parsed_text)
    if isinstance(payload, list) and payload:
        payload = payload[0]

    if isinstance(payload, dict):
        raw_action_text = str(payload.get("action", "")).strip()
        normalized_action, match_mode = _normalize_action_text(raw_action_text, legal_actions)
        if normalized_action is not None:
            rationale = payload.get("rationale")
            return ParsedDecisionResponse(
                action=normalized_action,
                confidence=_coerce_confidence(payload.get("confidence")),
                rationale=str(rationale).strip() if rationale is not None else None,
                parse_mode=f"json_{match_mode}",
                raw_action_text=raw_action_text or None,
            )

    normalized_action, match_mode = _normalize_action_text(parsed_text, legal_actions)
    if normalized_action is None:
        return None
    return ParsedDecisionResponse(
        action=normalized_action,
        confidence=None,
        rationale=None,
        parse_mode=f"text_{match_mode}",
        raw_action_text=parsed_text,
    )


def parse_action_response(response_text: str, legal_actions: tuple[Action, ...] | list[Action]) -> Action | None:
    parsed = parse_action_response_details(response_text, legal_actions)
    return parsed.action if parsed is not None else None
