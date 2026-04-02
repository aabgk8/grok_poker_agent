from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from poker_agent_v2.models import DecisionState, HandResult

from .types import GrokDecisionLog, MemoryExample


def _bucket_amount(value: int) -> str:
    if value <= 0:
        return "zero"
    if value <= 2:
        return "tiny"
    if value <= 8:
        return "small"
    if value <= 20:
        return "medium"
    if value <= 50:
        return "large"
    return "huge"


def _hole_card_tags(cards: tuple[str, ...]) -> tuple[str, ...]:
    if len(cards) != 2:
        return ()

    first_rank, second_rank = cards[0][0], cards[1][0]
    first_suit, second_suit = cards[0][1], cards[1][1]
    rank_order = "23456789TJQKA"
    first_index = rank_order.index(first_rank)
    second_index = rank_order.index(second_rank)

    tags = []
    if first_rank == second_rank:
        tags.append("pair")
    if first_suit == second_suit:
        tags.append("suited")
    if abs(first_index - second_index) == 1:
        tags.append("connected")
    if "A" in (first_rank, second_rank):
        tags.append("ace_high")
    if first_rank in "TJQKA" and second_rank in "TJQKA":
        tags.append("broadway")
    return tuple(tags)


def _state_tags(state: DecisionState) -> tuple[str, ...]:
    tags = list(_hole_card_tags(state.hole_cards))
    board_ranks = [card[0] for card in state.community_cards]
    if len(board_ranks) != len(set(board_ranks)):
        tags.append("paired_board")
    if state.community_cards and len({card[1] for card in state.community_cards}) == 1:
        tags.append("monotone_board")
    return tuple(sorted(set(tags)))


def memory_example_from_decision_log(log: GrokDecisionLog) -> MemoryExample:
    memory_id = f"hand_{log.hand_number}_{log.street}_{len(log.retrieved_memory_ids)}_{log.chosen_action}"
    return MemoryExample(
        memory_id=memory_id,
        street=log.street,
        pot_bucket=_bucket_amount(log.pot),
        call_bucket=_bucket_amount(log.amount_to_call),
        board_size=len(log.community_cards),
        chosen_action=log.chosen_action,
        outcome_bb=float(log.final_outcome_bb or 0.0),
        summary=(
            f"{log.street} spot, pot={log.pot}, to_call={log.amount_to_call}, "
            f"chose {log.chosen_action}, final hand result {float(log.final_outcome_bb or 0.0):+.2f} BB."
        ),
        source="self_play",
        tags=tuple(sorted(set(_hole_card_tags(tuple(log.hole_cards))))),
    )


def build_memory_examples_from_hand_results(
    hand_results: tuple[HandResult, ...] | list[HandResult],
    *,
    hero_seat: int = 0,
    big_blind: int = 2,
) -> list[MemoryExample]:
    examples: list[MemoryExample] = []
    for hand_result in hand_results:
        outcome_bb = hand_result.net_changes[hero_seat] / float(big_blind)
        for index, decision in enumerate(hand_result.decisions):
            if decision.acting_seat != hero_seat:
                continue
            examples.append(
                MemoryExample(
                    memory_id=f"hand_{hand_result.hand_number}_decision_{index}",
                    street=decision.street.value,
                    pot_bucket=_bucket_amount(decision.pot_before),
                    call_bucket=_bucket_amount(decision.amount_to_call),
                    board_size=len(decision.community_cards),
                    chosen_action=decision.action.value,
                    outcome_bb=outcome_bb,
                    summary=(
                        f"{decision.street.value} spot with pot {decision.pot_before} and call {decision.amount_to_call}. "
                        f"Hero chose {decision.action.value}; hand finished {outcome_bb:+.2f} BB."
                    ),
                    source="historical_match",
                    tags=(),
                )
            )
    return examples


@dataclass
class MemoryBank:
    examples: list[MemoryExample] = field(default_factory=list)

    def add(self, example: MemoryExample) -> None:
        self.examples.append(example)

    def extend(self, examples: list[MemoryExample]) -> None:
        self.examples.extend(examples)

    def retrieve(self, state: DecisionState, limit: int = 4, selection_mode: str = "balanced") -> list[MemoryExample]:
        if limit <= 0:
            return []

        state_tags = set(_state_tags(state))
        scored: list[tuple[tuple[float, float, float], MemoryExample]] = []
        total_examples = max(1, len(self.examples))
        for index, example in enumerate(self.examples):
            score = 0.0
            if example.street == state.street.value:
                score += 4.0
            if example.call_bucket == _bucket_amount(state.amount_to_call):
                score += 2.5
            if example.pot_bucket == _bucket_amount(state.pot):
                score += 2.0
            if example.board_size == len(state.community_cards):
                score += 1.0
            score += 0.5 * len(state_tags & set(example.tags))
            if score <= 0.0:
                continue
            recency_score = (index + 1) / total_examples
            if selection_mode == "recent":
                secondary = recency_score
            elif selection_mode == "positive":
                secondary = max(0.0, example.outcome_bb)
            elif selection_mode == "mistake_avoidance":
                secondary = max(0.0, -example.outcome_bb)
            else:
                secondary = abs(example.outcome_bb)
            scored.append(((score, secondary, recency_score), example))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def write_jsonl(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for example in self.examples:
                handle.write(json.dumps(example.to_dict()))
                handle.write("\n")
        return path

    @classmethod
    def from_jsonl(cls, path: Path) -> "MemoryBank":
        examples: list[MemoryExample] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                examples.append(MemoryExample.from_dict(json.loads(line)))
        return cls(examples=examples)
