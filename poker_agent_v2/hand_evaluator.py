from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable, Sequence

from poker_agent_v2.models import Card, HandEvaluation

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

RANK_LABELS_PLURAL = {
    2: "Twos",
    3: "Threes",
    4: "Fours",
    5: "Fives",
    6: "Sixes",
    7: "Sevens",
    8: "Eights",
    9: "Nines",
    10: "Tens",
    11: "Jacks",
    12: "Queens",
    13: "Kings",
    14: "Aces",
}


def _card_ranks(cards: Sequence[Card]) -> list[int]:
    return [RANK_VALUES[card[0]] for card in cards]


def _straight_high(ranks: Iterable[int]) -> int | None:
    unique = sorted(set(ranks), reverse=True)
    if len(unique) != 5:
        return None
    if unique == [14, 5, 4, 3, 2]:
        return 5
    if unique[0] - unique[-1] == 4:
        return unique[0]
    return None


def _describe_hand(category: int, tiebreaker: tuple[int, ...]) -> str:
    if category == 8:
        if tiebreaker[0] == 14:
            return "Royal Flush"
        return f"Straight Flush, {RANK_LABELS_PLURAL[tiebreaker[0]]} high"
    if category == 7:
        return f"Four of a Kind, {RANK_LABELS_PLURAL[tiebreaker[0]]}"
    if category == 6:
        return (
            f"Full House, {RANK_LABELS_PLURAL[tiebreaker[0]]} over "
            f"{RANK_LABELS_PLURAL[tiebreaker[1]]}"
        )
    if category == 5:
        return f"Flush, {RANK_LABELS_PLURAL[tiebreaker[0]]} high"
    if category == 4:
        return f"Straight, {RANK_LABELS_PLURAL[tiebreaker[0]]} high"
    if category == 3:
        return f"Three of a Kind, {RANK_LABELS_PLURAL[tiebreaker[0]]}"
    if category == 2:
        return (
            f"Two Pair, {RANK_LABELS_PLURAL[tiebreaker[0]]} and "
            f"{RANK_LABELS_PLURAL[tiebreaker[1]]}"
        )
    if category == 1:
        return f"Pair of {RANK_LABELS_PLURAL[tiebreaker[0]]}"
    return f"High Card, {RANK_LABELS_PLURAL[tiebreaker[0]]}"


def evaluate_five_card_hand(cards: Sequence[Card]) -> HandEvaluation:
    if len(cards) != 5:
        raise ValueError("Five-card evaluation requires exactly 5 cards.")

    ranks = _card_ranks(cards)
    suits = [card[1] for card in cards]
    counts = Counter(ranks)
    count_pattern = sorted(counts.values(), reverse=True)
    sorted_by_frequency = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)
    sorted_ranks_desc = tuple(sorted(ranks, reverse=True))
    is_flush = len(set(suits)) == 1
    straight_high = _straight_high(ranks)

    if is_flush and straight_high is not None:
        tiebreaker = (straight_high,)
        return HandEvaluation(8, tiebreaker, _describe_hand(8, tiebreaker), tuple(cards))

    if count_pattern == [4, 1]:
        quad_rank = sorted_by_frequency[0][0]
        kicker = sorted_by_frequency[1][0]
        tiebreaker = (quad_rank, kicker)
        return HandEvaluation(7, tiebreaker, _describe_hand(7, tiebreaker), tuple(cards))

    if count_pattern == [3, 2]:
        trips_rank = sorted_by_frequency[0][0]
        pair_rank = sorted_by_frequency[1][0]
        tiebreaker = (trips_rank, pair_rank)
        return HandEvaluation(6, tiebreaker, _describe_hand(6, tiebreaker), tuple(cards))

    if is_flush:
        tiebreaker = sorted_ranks_desc
        return HandEvaluation(5, tiebreaker, _describe_hand(5, tiebreaker), tuple(cards))

    if straight_high is not None:
        tiebreaker = (straight_high,)
        return HandEvaluation(4, tiebreaker, _describe_hand(4, tiebreaker), tuple(cards))

    if count_pattern == [3, 1, 1]:
        trips_rank = sorted_by_frequency[0][0]
        kickers = tuple(rank for rank, count in sorted_by_frequency[1:] for _ in range(count))
        tiebreaker = (trips_rank,) + kickers
        return HandEvaluation(3, tiebreaker, _describe_hand(3, tiebreaker), tuple(cards))

    if count_pattern == [2, 2, 1]:
        pair_ranks = tuple(rank for rank, count in sorted_by_frequency if count == 2)
        kicker = next(rank for rank, count in sorted_by_frequency if count == 1)
        tiebreaker = pair_ranks + (kicker,)
        return HandEvaluation(2, tiebreaker, _describe_hand(2, tiebreaker), tuple(cards))

    if count_pattern == [2, 1, 1, 1]:
        pair_rank = sorted_by_frequency[0][0]
        kickers = tuple(rank for rank, count in sorted_by_frequency[1:] for _ in range(count))
        tiebreaker = (pair_rank,) + kickers
        return HandEvaluation(1, tiebreaker, _describe_hand(1, tiebreaker), tuple(cards))

    tiebreaker = sorted_ranks_desc
    return HandEvaluation(0, tiebreaker, _describe_hand(0, tiebreaker), tuple(cards))


def evaluate_hand(hole_cards: Sequence[Card], community_cards: Sequence[Card] = ()) -> HandEvaluation:
    all_cards = tuple(hole_cards) + tuple(community_cards)
    if len(all_cards) < 5:
        raise ValueError("Hand evaluation requires at least 5 total cards.")

    best_hand: HandEvaluation | None = None
    for combo in combinations(all_cards, 5):
        candidate = evaluate_five_card_hand(combo)
        if best_hand is None or candidate.score > best_hand.score:
            best_hand = candidate

    if best_hand is None:
        raise RuntimeError("Failed to evaluate hand.")
    return best_hand


def compare_hands(
    first_hole_cards: Sequence[Card],
    second_hole_cards: Sequence[Card],
    community_cards: Sequence[Card],
) -> tuple[int, HandEvaluation, HandEvaluation]:
    first_eval = evaluate_hand(first_hole_cards, community_cards)
    second_eval = evaluate_hand(second_hole_cards, community_cards)

    if first_eval.score > second_eval.score:
        return 1, first_eval, second_eval
    if second_eval.score > first_eval.score:
        return -1, first_eval, second_eval
    return 0, first_eval, second_eval
