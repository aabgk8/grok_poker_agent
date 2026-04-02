from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Mapping

from poker_agent_v2.enums import Action, Street

Card = str


@dataclass(frozen=True)
class ActionDetail:
    action: Action
    amount: int
    raise_size: int = 0

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass
class PlayerState:
    seat: int
    name: str
    chips: int
    hole_cards: list[Card] = field(default_factory=list)
    position: str = ""
    street_bet: int = 0
    hand_bet: int = 0
    folded: bool = False
    all_in: bool = False

    def reset_for_hand(self) -> None:
        self.hole_cards = []
        self.position = ""
        self.street_bet = 0
        self.hand_bet = 0
        self.folded = False
        self.all_in = False


@dataclass(frozen=True)
class PlayerView:
    seat: int
    name: str
    chips: int
    position: str
    street_bet: int
    hand_bet: int
    folded: bool
    all_in: bool

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class HandEvaluation:
    category: int
    tiebreaker: tuple[int, ...]
    name: str
    best_five: tuple[Card, ...]

    @property
    def score(self) -> tuple[int, tuple[int, ...]]:
        return (self.category, self.tiebreaker)


@dataclass(frozen=True)
class DecisionState:
    hand_number: int
    acting_seat: int
    street: Street
    pot: int
    amount_to_call: int
    hole_cards: tuple[Card, ...]
    community_cards: tuple[Card, ...]
    legal_actions: Mapping[Action, ActionDetail]
    players: tuple[PlayerView, ...]
    history: tuple[str, ...]

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class HandEvent:
    hand_number: int
    street: Street
    event_index: int
    event_type: str
    seat: int | None
    action: Action | None
    amount: int
    pot: int
    description: str
    community_cards: tuple[Card, ...]
    stacks: Mapping[int, int]

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class DecisionRecord:
    hand_number: int
    decision_index: int
    acting_seat: int
    street: Street
    action: Action
    action_index: int
    amount_to_call: int
    legal_action_indices: tuple[int, ...]
    chosen_amount: int
    chosen_raise_size: int
    pot_before: int
    pot_after: int
    community_cards: tuple[Card, ...]
    hole_cards: tuple[Card, ...]
    stacks_before: Mapping[int, int]
    stacks_after: Mapping[int, int]
    hand_over: bool

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class ShowdownRecord:
    board: tuple[Card, ...]
    seat_to_hole_cards: Mapping[int, tuple[Card, ...]]
    seat_to_hand_name: Mapping[int, str]
    winner_seats: tuple[int, ...]

    def to_dict(self) -> dict:
        return _serialize_value(asdict(self))


@dataclass(frozen=True)
class HandResult:
    hand_number: int
    street: Street
    winner_seats: tuple[int, ...]
    pot: int
    starting_stacks: Mapping[int, int]
    net_changes: Mapping[int, int]
    final_stacks: Mapping[int, int]
    hole_cards: Mapping[int, tuple[Card, ...]]
    community_cards: tuple[Card, ...]
    history: tuple[str, ...]
    events: tuple[HandEvent, ...] = ()
    decisions: tuple[DecisionRecord, ...] = ()
    showdown: ShowdownRecord | None = None
    showdown_text: str | None = None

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
