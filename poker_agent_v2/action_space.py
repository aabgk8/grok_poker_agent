from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from poker_agent_v2.enums import Action
from poker_agent_v2.models import ActionDetail


@dataclass(frozen=True)
class BetSizing:
    name: str
    pot_fraction: float | None
    aggressive: bool


@dataclass(frozen=True)
class ActionSpec:
    action: Action
    index: int
    label: str
    sizing: BetSizing


ACTION_SEQUENCE = (
    Action.FOLD,
    Action.CHECK_CALL,
    Action.RAISE_HALF_POT,
    Action.RAISE_FULL_POT,
)

ACTION_SPECS = {
    Action.FOLD: ActionSpec(
        action=Action.FOLD,
        index=0,
        label="Fold",
        sizing=BetSizing(name="fold", pot_fraction=None, aggressive=False),
    ),
    Action.CHECK_CALL: ActionSpec(
        action=Action.CHECK_CALL,
        index=1,
        label="Check/Call",
        sizing=BetSizing(name="check_call", pot_fraction=0.0, aggressive=False),
    ),
    Action.RAISE_HALF_POT: ActionSpec(
        action=Action.RAISE_HALF_POT,
        index=2,
        label="Raise Half Pot",
        sizing=BetSizing(name="half_pot", pot_fraction=0.5, aggressive=True),
    ),
    Action.RAISE_FULL_POT: ActionSpec(
        action=Action.RAISE_FULL_POT,
        index=3,
        label="Raise Full Pot",
        sizing=BetSizing(name="full_pot", pot_fraction=1.0, aggressive=True),
    ),
}

ACTION_TO_INDEX = {action: spec.index for action, spec in ACTION_SPECS.items()}
INDEX_TO_ACTION = {spec.index: action for action, spec in ACTION_SPECS.items()}


def action_to_index(action: Action) -> int:
    return ACTION_TO_INDEX[action]


def index_to_action(index: int) -> Action:
    return INDEX_TO_ACTION[index]


def action_mask(legal_actions: Mapping[Action, ActionDetail]) -> tuple[int, ...]:
    return tuple(1 if action in legal_actions else 0 for action in ACTION_SEQUENCE)


def legal_action_indices(legal_actions: Mapping[Action, ActionDetail]) -> tuple[int, ...]:
    return tuple(index for index, allowed in enumerate(action_mask(legal_actions)) if allowed)
