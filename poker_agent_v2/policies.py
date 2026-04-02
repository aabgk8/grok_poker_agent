from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

from poker_agent_v2.enums import Action, Street
from poker_agent_v2.hand_evaluator import evaluate_hand
from poker_agent_v2.models import DecisionState, HandResult

RANK_VALUES = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}


def _preflop_strength(hole_cards: tuple[str, ...]) -> float:
    ranks = sorted((RANK_VALUES[card[0]] for card in hole_cards), reverse=True)
    suits = [card[1] for card in hole_cards]
    high, low = ranks
    is_pair = high == low
    is_suited = suits[0] == suits[1]
    gap = high - low

    if is_pair:
        return min(1.0, 0.55 + (high / 14.0) * 0.45)

    strength = 0.18 + (high / 14.0) * 0.30 + (low / 14.0) * 0.10
    if is_suited:
        strength += 0.12
    if gap <= 4:
        strength += max(0.0, 0.12 - gap * 0.025)
    if high >= 13:
        strength += 0.08
    return min(1.0, strength)


def _postflop_strength(state: DecisionState) -> float:
    evaluation = evaluate_hand(state.hole_cards, state.community_cards)
    base_strength = {
        0: 0.20,
        1: 0.45,
        2: 0.62,
        3: 0.74,
        4: 0.79,
        5: 0.84,
        6: 0.91,
        7: 0.97,
        8: 1.00,
    }[evaluation.category]
    kicker_bonus = min(0.08, sum(evaluation.tiebreaker[:2]) / 200.0)
    return min(1.0, base_strength + kicker_bonus)


def _straight_draw_strength(cards: tuple[str, ...]) -> float:
    ranks = {RANK_VALUES[card[0]] for card in cards}
    if 14 in ranks:
        ranks.add(1)

    open_ended = False
    gutshot = False
    for start in range(1, 11):
        window = set(range(start, start + 5))
        hits = len(window & ranks)
        if hits == 4:
            missing = sorted(window - ranks)
            if missing[0] in (start, start + 4):
                open_ended = True
            else:
                gutshot = True

    if open_ended:
        return 0.68
    if gutshot:
        return 0.54
    return 0.0


def _flush_draw_strength(cards: tuple[str, ...], street: Street) -> float:
    suit_counts = Counter(card[1] for card in cards)
    max_suit_count = max(suit_counts.values(), default=0)

    if max_suit_count >= 5:
        return 1.0
    if max_suit_count == 4:
        return 0.72
    if street == Street.FLOP and max_suit_count == 3:
        return 0.28
    return 0.0


def estimate_draw_potential(state: DecisionState) -> float:
    if state.street == Street.PREFLOP or len(state.community_cards) >= 5:
        return 0.0

    cards = tuple(state.hole_cards + state.community_cards)
    flush_draw = _flush_draw_strength(cards, state.street)
    straight_draw = _straight_draw_strength(cards)
    if flush_draw > 0.0 and straight_draw > 0.0:
        return min(1.0, max(flush_draw, straight_draw) + 0.08)
    return max(flush_draw, straight_draw)


def estimate_strength(state: DecisionState) -> float:
    if state.street == Street.PREFLOP:
        return _preflop_strength(state.hole_cards)
    return _postflop_strength(state)


@dataclass(frozen=True)
class OpponentProfile:
    key: str
    display_name: str
    preflop_continue_threshold: float
    preflop_raise_threshold: float
    postflop_continue_threshold: float
    postflop_raise_threshold: float
    pot_odds_sensitivity: float
    stack_pressure_sensitivity: float
    call_margin: float
    bluff_frequency: float
    semi_bluff_frequency: float
    strong_raise_frequency: float
    full_pot_raise_frequency: float
    trap_check_frequency: float
    randomness: float
    draw_bias: float


OPPONENT_PROFILES = {
    "random": OpponentProfile(
        key="random",
        display_name="Random Opponent",
        preflop_continue_threshold=0.12,
        preflop_raise_threshold=0.34,
        postflop_continue_threshold=0.24,
        postflop_raise_threshold=0.48,
        pot_odds_sensitivity=0.04,
        stack_pressure_sensitivity=0.02,
        call_margin=0.16,
        bluff_frequency=0.18,
        semi_bluff_frequency=0.28,
        strong_raise_frequency=0.48,
        full_pot_raise_frequency=0.25,
        trap_check_frequency=0.01,
        randomness=0.28,
        draw_bias=0.68,
    ),
    "intermediate": OpponentProfile(
        key="intermediate",
        display_name="Intermediate Opponent",
        preflop_continue_threshold=0.33,
        preflop_raise_threshold=0.58,
        postflop_continue_threshold=0.42,
        postflop_raise_threshold=0.68,
        pot_odds_sensitivity=0.32,
        stack_pressure_sensitivity=0.14,
        call_margin=0.03,
        bluff_frequency=0.04,
        semi_bluff_frequency=0.16,
        strong_raise_frequency=0.56,
        full_pot_raise_frequency=0.24,
        trap_check_frequency=0.06,
        randomness=0.07,
        draw_bias=0.84,
    ),
    "advanced": OpponentProfile(
        key="advanced",
        display_name="Advanced Opponent",
        preflop_continue_threshold=0.25,
        preflop_raise_threshold=0.55,
        postflop_continue_threshold=0.34,
        postflop_raise_threshold=0.63,
        pot_odds_sensitivity=0.42,
        stack_pressure_sensitivity=0.18,
        call_margin=0.02,
        bluff_frequency=0.03,
        semi_bluff_frequency=0.20,
        strong_raise_frequency=0.78,
        full_pot_raise_frequency=0.45,
        trap_check_frequency=0.15,
        randomness=0.02,
        draw_bias=0.95,
    ),
}


class Policy(ABC):
    def __init__(self, name: str, rng: random.Random | None = None) -> None:
        self.name = name
        self.rng = rng or random.Random()

    @abstractmethod
    def select_action(self, state: DecisionState) -> Action:
        raise NotImplementedError

    def on_hand_end(self, result: HandResult, seat: int) -> None:
        del result
        del seat


class RandomPolicy(Policy):
    def select_action(self, state: DecisionState) -> Action:
        return self.rng.choice(list(state.legal_actions.keys()))


class HeuristicPolicy(Policy):
    def __init__(
        self,
        name: str,
        aggression: float = 0.55,
        bluff_frequency: float = 0.04,
        call_margin: float = 0.05,
        rng: random.Random | None = None,
        profile: OpponentProfile | None = None,
    ) -> None:
        super().__init__(name=name, rng=rng)
        if profile is None:
            profile = OpponentProfile(
                key="heuristic",
                display_name=name,
                preflop_continue_threshold=0.30,
                preflop_raise_threshold=max(0.45, 0.72 - aggression * 0.30),
                postflop_continue_threshold=0.40,
                postflop_raise_threshold=max(0.56, 0.80 - aggression * 0.25),
                pot_odds_sensitivity=0.25,
                stack_pressure_sensitivity=0.10,
                call_margin=call_margin,
                bluff_frequency=bluff_frequency,
                semi_bluff_frequency=max(0.10, bluff_frequency * 2.5),
                strong_raise_frequency=aggression,
                full_pot_raise_frequency=max(0.15, aggression * 0.45),
                trap_check_frequency=max(0.02, (1.0 - aggression) * 0.10),
                randomness=max(0.02, (1.0 - aggression) * 0.08),
                draw_bias=0.86,
            )
        self.profile = profile

    def _select_raise_action(self, legal_actions: dict[Action, object], made_strength: float, raise_threshold: float) -> Action:
        wants_full_pot = (
            Action.RAISE_FULL_POT in legal_actions
            and made_strength >= raise_threshold + 0.12
            and self.rng.random() < self.profile.full_pot_raise_frequency
        )
        if wants_full_pot:
            return Action.RAISE_FULL_POT
        if Action.RAISE_HALF_POT in legal_actions:
            return Action.RAISE_HALF_POT
        return Action.RAISE_FULL_POT

    def select_action(self, state: DecisionState) -> Action:
        legal = state.legal_actions
        amount_to_call = state.amount_to_call
        acting_player = next(player for player in state.players if player.seat == state.acting_seat)

        made_strength = estimate_strength(state)
        draw_strength = estimate_draw_potential(state)
        noise = self.rng.uniform(-self.profile.randomness, self.profile.randomness)
        made_strength = min(1.0, max(0.0, made_strength + noise))
        draw_strength = min(1.0, max(0.0, draw_strength * self.profile.draw_bias + noise * 0.5))

        is_preflop = state.street == Street.PREFLOP
        continue_threshold = (
            self.profile.preflop_continue_threshold
            if is_preflop
            else self.profile.postflop_continue_threshold
        )
        raise_threshold = (
            self.profile.preflop_raise_threshold
            if is_preflop
            else self.profile.postflop_raise_threshold
        )

        pot_odds = 0.0 if amount_to_call == 0 else amount_to_call / max(1, state.pot + amount_to_call)
        stack_pressure = 0.0 if amount_to_call == 0 else amount_to_call / max(1, acting_player.chips + amount_to_call)
        continue_threshold = max(
            0.0,
            continue_threshold - self.profile.pot_odds_sensitivity * pot_odds + self.profile.stack_pressure_sensitivity * stack_pressure,
        )
        raise_threshold = min(
            1.0,
            max(0.0, raise_threshold + 0.5 * self.profile.stack_pressure_sensitivity * stack_pressure),
        )

        can_raise = Action.RAISE_HALF_POT in legal or Action.RAISE_FULL_POT in legal
        bluff_roll = self.rng.random() < self.profile.bluff_frequency
        semi_bluff_roll = (
            can_raise
            and draw_strength >= max(continue_threshold - 0.05, 0.0)
            and self.rng.random() < self.profile.semi_bluff_frequency
        )
        value_raise_roll = (
            can_raise
            and made_strength >= raise_threshold
            and self.rng.random() < self.profile.strong_raise_frequency
        )
        trap_roll = self.rng.random() < self.profile.trap_check_frequency

        if amount_to_call == 0:
            if value_raise_roll and not trap_roll:
                return self._select_raise_action(legal, made_strength, raise_threshold)
            if semi_bluff_roll:
                return Action.RAISE_HALF_POT if Action.RAISE_HALF_POT in legal else Action.CHECK_CALL
            if bluff_roll and can_raise:
                return Action.RAISE_HALF_POT if Action.RAISE_HALF_POT in legal else Action.CHECK_CALL
            return Action.CHECK_CALL

        if value_raise_roll:
            return self._select_raise_action(legal, made_strength, raise_threshold)

        if semi_bluff_roll:
            return Action.RAISE_HALF_POT if Action.RAISE_HALF_POT in legal else Action.CHECK_CALL

        continue_score = max(made_strength, draw_strength)
        if continue_score + self.profile.call_margin >= continue_threshold:
            return Action.CHECK_CALL

        if bluff_roll and can_raise and amount_to_call <= max(1, state.pot // 4):
            return Action.RAISE_HALF_POT if Action.RAISE_HALF_POT in legal else Action.CHECK_CALL

        return Action.FOLD if Action.FOLD in legal else Action.CHECK_CALL


def build_policy(kind: str, name: str, seed: int | None = None) -> Policy:
    rng = random.Random(seed)
    normalized = kind.strip().lower()

    if normalized in OPPONENT_PROFILES:
        profile = OPPONENT_PROFILES[normalized]
        return HeuristicPolicy(name=name or profile.display_name, rng=rng, profile=profile)
    if normalized == "pure_random":
        return RandomPolicy(name=name, rng=rng)
    if normalized == "heuristic":
        return HeuristicPolicy(name=name, rng=rng)
    if normalized == "heuristic_aggressive":
        profile = OpponentProfile(
            key="heuristic_aggressive",
            display_name=name,
            preflop_continue_threshold=0.26,
            preflop_raise_threshold=0.50,
            postflop_continue_threshold=0.36,
            postflop_raise_threshold=0.62,
            pot_odds_sensitivity=0.24,
            stack_pressure_sensitivity=0.08,
            call_margin=0.05,
            bluff_frequency=0.08,
            semi_bluff_frequency=0.24,
            strong_raise_frequency=0.75,
            full_pot_raise_frequency=0.36,
            trap_check_frequency=0.04,
            randomness=0.08,
            draw_bias=0.88,
        )
        return HeuristicPolicy(name=name, rng=rng, profile=profile)
    if normalized == "heuristic_tight":
        profile = OpponentProfile(
            key="heuristic_tight",
            display_name=name,
            preflop_continue_threshold=0.36,
            preflop_raise_threshold=0.62,
            postflop_continue_threshold=0.46,
            postflop_raise_threshold=0.72,
            pot_odds_sensitivity=0.28,
            stack_pressure_sensitivity=0.12,
            call_margin=0.02,
            bluff_frequency=0.01,
            semi_bluff_frequency=0.10,
            strong_raise_frequency=0.38,
            full_pot_raise_frequency=0.18,
            trap_check_frequency=0.08,
            randomness=0.05,
            draw_bias=0.82,
        )
        return HeuristicPolicy(name=name, rng=rng, profile=profile)

    raise ValueError(f"Unknown policy kind: {kind}")
