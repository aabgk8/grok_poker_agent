from __future__ import annotations

import random
from dataclasses import dataclass

from poker_agent_v2.enums import Action
from poker_agent_v2.models import HandResult
from poker_agent_v2.policies import Policy
from poker_agent_v2.texas_holdem_env import TexasHoldEmEnv


@dataclass(frozen=True)
class MatchResult:
    hands_played: int
    hero_final_stack: int
    opponent_final_stack: int
    hero_net_chips: int
    hero_bb_per_hand: float
    hand_results: tuple[HandResult, ...]


def _safe_action(action: Action, state) -> Action:
    if action in state.legal_actions:
        return action
    if Action.CHECK_CALL in state.legal_actions:
        return Action.CHECK_CALL
    if Action.FOLD in state.legal_actions:
        return Action.FOLD
    return next(iter(state.legal_actions))


def _print_hand_summary(result: HandResult) -> None:
    stacks = result.final_stacks
    hero_change = result.net_changes[0]
    opponent_change = result.net_changes[1]
    winner_text = ",".join(str(seat) for seat in result.winner_seats)
    print(
        f"Hand {result.hand_number}: winners={winner_text}, pot={result.pot}, "
        f"hero_delta={hero_change}, opp_delta={opponent_change}, "
        f"hero_stack={stacks[0]}, opp_stack={stacks[1]}"
    )
    if result.showdown_text:
        print(f"  {result.showdown_text}")


def run_local_match(
    hero_policy: Policy,
    opponent_policy: Policy,
    num_hands: int = 100,
    starting_stack: int = 200,
    small_blind: int = 1,
    big_blind: int = 2,
    seed: int | None = None,
    verbose: int = 0,
) -> MatchResult:
    root_rng = random.Random(seed)
    env = TexasHoldEmEnv(
        starting_stack=starting_stack,
        small_blind=small_blind,
        big_blind=big_blind,
        seed=root_rng.randrange(1_000_000_000),
    )

    policies = {0: hero_policy, 1: opponent_policy}
    hand_results: list[HandResult] = []

    while len(hand_results) < num_hands and all(player.chips > 0 for player in env.players):
        state, immediate_result = env.reset_hand()

        if immediate_result is not None:
            hand_results.append(immediate_result)
            for seat, policy in policies.items():
                policy.on_hand_end(immediate_result, seat=seat)
            if verbose >= 1:
                _print_hand_summary(immediate_result)
            continue

        if verbose >= 1:
            positions = {player.seat: player.position for player in env.players}
            print(
                f"\nHand {env.hand_number} | dealer=Seat {env.dealer_seat} | "
                f"Seat 0={positions[0]} {env.players[0].hole_cards} | "
                f"Seat 1={positions[1]} {env.players[1].hole_cards}"
            )

        while True:
            if state is None:
                raise RuntimeError("Expected a live state for a hand that is not over.")
            acting_seat = state.acting_seat
            action = policies[acting_seat].select_action(state)
            action = _safe_action(action, state)

            if verbose >= 2:
                print(
                    f"Seat {acting_seat} acts {action.value} "
                    f"(to_call={state.amount_to_call}, pot={state.pot})"
                )

            next_state, result = env.step(action)
            if result is not None:
                hand_results.append(result)
                for seat, policy in policies.items():
                    policy.on_hand_end(result, seat=seat)
                if verbose >= 1:
                    _print_hand_summary(result)
                break

            if next_state is None:
                raise RuntimeError("Environment returned no state before the hand ended.")
            state = next_state

    hero_final_stack = env.players[0].chips
    opponent_final_stack = env.players[1].chips
    hero_net = hero_final_stack - starting_stack
    hero_bb_per_hand = hero_net / big_blind / max(1, len(hand_results))

    return MatchResult(
        hands_played=len(hand_results),
        hero_final_stack=hero_final_stack,
        opponent_final_stack=opponent_final_stack,
        hero_net_chips=hero_net,
        hero_bb_per_hand=hero_bb_per_hand,
        hand_results=tuple(hand_results),
    )
