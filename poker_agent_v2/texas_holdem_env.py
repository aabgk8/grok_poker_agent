from __future__ import annotations

import math
import random

from poker_agent_v2.action_space import action_to_index, legal_action_indices
from poker_agent_v2.enums import Action, Street
from poker_agent_v2.hand_evaluator import compare_hands, evaluate_hand
from poker_agent_v2.models import (
    ActionDetail,
    DecisionState,
    DecisionRecord,
    HandEvent,
    HandResult,
    PlayerState,
    PlayerView,
    ShowdownRecord,
)


class TexasHoldEmEnv:
    """
    Simplified heads-up no-limit Hold'em environment.

    The action space intentionally stays small for easier experimentation:
    fold, check/call, raise half pot, and raise full pot, with at most one
    raise per street. The important part is that chip accounting and showdown
    resolution are now internally consistent and hand-level rewards can be read
    directly from the final stack deltas.
    """

    def __init__(
        self,
        starting_stack: int = 200,
        small_blind: int = 1,
        big_blind: int = 2,
        max_raises_per_street: int = 1,
        seed: int | None = None,
    ) -> None:
        if starting_stack <= 0:
            raise ValueError("starting_stack must be positive.")
        if small_blind <= 0 or big_blind <= 0:
            raise ValueError("Blind sizes must be positive.")
        if small_blind >= big_blind:
            raise ValueError("small_blind must be smaller than big_blind.")

        self.starting_stack = starting_stack
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.max_raises_per_street = max_raises_per_street
        self.rng = random.Random(seed)

        self.players = [
            PlayerState(seat=0, name="Hero", chips=starting_stack),
            PlayerState(seat=1, name="Opponent", chips=starting_stack),
        ]
        self.dealer_seat = 1
        self.small_blind_seat = 0
        self.big_blind_seat = 1
        self.hand_number = 0
        self.street = Street.PREFLOP
        self.pot = 0
        self.deck: list[str] = []
        self.community_cards: list[str] = []
        self.pending_to_act: list[int] = []
        self.raises_this_street = 0
        self.hand_start_stacks: dict[int, int] = {}
        self.history: list[str] = []
        self.hand_events: list[HandEvent] = []
        self.hand_decisions: list[DecisionRecord] = []
        self.hand_over = False
        self._latest_result: HandResult | None = None
        self._event_index = 0
        self._decision_index = 0
        self._showdown_record: ShowdownRecord | None = None

    def _create_deck(self) -> list[str]:
        suits = ("H", "D", "C", "S")
        ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
        return [f"{rank}{suit}" for suit in suits for rank in ranks]

    def _shuffle_new_deck(self) -> None:
        self.deck = self._create_deck()
        self.rng.shuffle(self.deck)

    def _draw(self, count: int) -> list[str]:
        drawn = self.deck[:count]
        self.deck = self.deck[count:]
        return drawn

    def _active_seats(self) -> list[int]:
        return [player.seat for player in self.players if not player.folded]

    def _players_with_chips(self) -> list[int]:
        return [player.seat for player in self.players if not player.folded and player.chips > 0]

    def _odd_chip_priority(self) -> list[int]:
        return [(self.dealer_seat + 1) % 2, self.dealer_seat]

    def _commit(self, seat: int, requested_amount: int) -> int:
        player = self.players[seat]
        committed = min(requested_amount, player.chips)
        player.chips -= committed
        player.street_bet += committed
        player.hand_bet += committed
        player.all_in = player.chips == 0
        self.pot += committed
        return committed

    def _stack_map(self) -> dict[int, int]:
        return {player.seat: player.chips for player in self.players}

    def _log(self, message: str) -> None:
        self.history.append(message)

    def _record_event(
        self,
        event_type: str,
        description: str,
        seat: int | None = None,
        action: Action | None = None,
        amount: int = 0,
    ) -> None:
        self._log(description)
        self.hand_events.append(
            HandEvent(
                hand_number=self.hand_number,
                street=self.street,
                event_index=self._event_index,
                event_type=event_type,
                seat=seat,
                action=action,
                amount=amount,
                pot=self.pot,
                description=description,
                community_cards=tuple(self.community_cards),
                stacks=self._stack_map(),
            )
        )
        self._event_index += 1

    def _betting_order(self) -> list[int]:
        if self.street == Street.PREFLOP:
            return [self.small_blind_seat, self.big_blind_seat]
        return [self.big_blind_seat, self.small_blind_seat]

    def _current_highest_bet(self) -> int:
        active = self._active_seats()
        if not active:
            return 0
        return max(self.players[seat].street_bet for seat in active)

    def _start_betting_round(self) -> None:
        acting_players = self._players_with_chips()
        highest_bet = self._current_highest_bet()
        order = []

        for seat in self._betting_order():
            player = self.players[seat]
            if player.folded or player.chips <= 0:
                continue
            if len(acting_players) >= 2 or player.street_bet < highest_bet:
                order.append(seat)

        self.pending_to_act = order

    def _deal_next_street(self) -> None:
        for player in self.players:
            player.street_bet = 0

        self.raises_this_street = 0

        if self.street == Street.PREFLOP:
            self.street = Street.FLOP
            self.community_cards.extend(self._draw(3))
            self._record_event("street", f"Flop: {self.community_cards}")
        elif self.street == Street.FLOP:
            self.street = Street.TURN
            self.community_cards.extend(self._draw(1))
            self._record_event("street", f"Turn: [{self.community_cards[-1]}]")
        elif self.street == Street.TURN:
            self.street = Street.RIVER
            self.community_cards.extend(self._draw(1))
            self._record_event("street", f"River: [{self.community_cards[-1]}]")
        else:
            raise RuntimeError("Cannot deal a next street from the current state.")

        self._start_betting_round()

    def _amount_to_call(self, seat: int) -> int:
        return max(0, self._current_highest_bet() - self.players[seat].street_bet)

    def _can_raise(self, seat: int) -> bool:
        return (
            self.raises_this_street < self.max_raises_per_street
            and self.players[seat].chips > self._amount_to_call(seat)
            and len(self._players_with_chips()) >= 2
        )

    def _raise_options(self, seat: int) -> dict[Action, ActionDetail]:
        player = self.players[seat]
        amount_to_call = self._amount_to_call(seat)
        options: dict[Action, ActionDetail] = {}

        if not self._can_raise(seat):
            return options

        raise_targets = {
            Action.RAISE_HALF_POT: max(self.big_blind, math.ceil(self.pot / 2)),
            Action.RAISE_FULL_POT: max(self.big_blind, self.pot),
        }

        for action, raise_size in raise_targets.items():
            total_amount = min(player.chips, amount_to_call + raise_size)
            if total_amount > amount_to_call:
                options[action] = ActionDetail(action=action, amount=total_amount, raise_size=raise_size)

        return options

    def legal_actions_for(self, seat: int) -> dict[Action, ActionDetail]:
        if self.hand_over:
            return {}
        if not self.pending_to_act or self.pending_to_act[0] != seat:
            return {}

        player = self.players[seat]
        if player.folded or player.chips <= 0:
            return {}

        amount_to_call = self._amount_to_call(seat)
        actions: dict[Action, ActionDetail] = {}

        if amount_to_call > 0:
            actions[Action.FOLD] = ActionDetail(action=Action.FOLD, amount=0)

        actions[Action.CHECK_CALL] = ActionDetail(
            action=Action.CHECK_CALL,
            amount=min(amount_to_call, player.chips),
        )
        actions.update(self._raise_options(seat))
        return actions

    def _build_state(self, seat: int) -> DecisionState:
        player_views = tuple(
            PlayerView(
                seat=player.seat,
                name=player.name,
                chips=player.chips,
                position=player.position,
                street_bet=player.street_bet,
                hand_bet=player.hand_bet,
                folded=player.folded,
                all_in=player.all_in,
            )
            for player in self.players
        )

        return DecisionState(
            hand_number=self.hand_number,
            acting_seat=seat,
            street=self.street,
            pot=self.pot,
            amount_to_call=self._amount_to_call(seat),
            hole_cards=tuple(self.players[seat].hole_cards),
            community_cards=tuple(self.community_cards),
            legal_actions=self.legal_actions_for(seat),
            players=player_views,
            history=tuple(self.history[-12:]),
        )

    def reset_hand(self) -> tuple[DecisionState | None, HandResult | None]:
        if any(player.chips <= 0 for player in self.players):
            raise RuntimeError("Cannot start a new hand after a player is busted.")

        self.hand_number += 1
        self.dealer_seat = (self.dealer_seat + 1) % 2
        self.small_blind_seat = self.dealer_seat
        self.big_blind_seat = 1 - self.dealer_seat
        self.street = Street.PREFLOP
        self.pot = 0
        self.community_cards = []
        self.history = []
        self.hand_events = []
        self.hand_decisions = []
        self.hand_over = False
        self._latest_result = None
        self.raises_this_street = 0
        self._event_index = 0
        self._decision_index = 0
        self._showdown_record = None
        self.hand_start_stacks = {player.seat: player.chips for player in self.players}
        self._shuffle_new_deck()

        for player in self.players:
            player.reset_for_hand()
            player.hole_cards = self._draw(2)

        self.players[self.small_blind_seat].position = "SB"
        self.players[self.big_blind_seat].position = "BB"

        sb_posted = self._commit(self.small_blind_seat, self.small_blind)
        bb_posted = self._commit(self.big_blind_seat, self.big_blind)
        self._record_event(
            "hand_start",
            f"Hand {self.hand_number} start: dealer=Seat {self.dealer_seat}, "
            f"SB=Seat {self.small_blind_seat}, BB=Seat {self.big_blind_seat}"
        )
        self._record_event(
            "blind_post",
            f"Seat {self.small_blind_seat} posts small blind {sb_posted}",
            seat=self.small_blind_seat,
            amount=sb_posted,
        )
        self._record_event(
            "blind_post",
            f"Seat {self.big_blind_seat} posts big blind {bb_posted}",
            seat=self.big_blind_seat,
            amount=bb_posted,
        )

        self._start_betting_round()
        result = self._maybe_advance_or_resolve()

        if result is not None:
            return None, result
        if self.hand_over or not self.pending_to_act:
            raise RuntimeError("Expected an acting player after hand reset.")
        return self._build_state(self.pending_to_act[0]), None

    def _award_pot(self, winner_seats: tuple[int, ...], showdown_text: str | None) -> HandResult:
        pot_to_award = self.pot
        share = pot_to_award // len(winner_seats)
        remainder = pot_to_award % len(winner_seats)

        ordered_winners = [seat for seat in self._odd_chip_priority() if seat in winner_seats]
        for index, seat in enumerate(ordered_winners):
            payout = share + (1 if index < remainder else 0)
            self.players[seat].chips += payout

        self.pot = 0
        self.hand_over = True
        self.street = Street.SHOWDOWN if showdown_text else self.street

        final_stacks = {player.seat: player.chips for player in self.players}
        net_changes = {
            seat: final_stacks[seat] - self.hand_start_stacks[seat]
            for seat in final_stacks
        }

        result = HandResult(
            hand_number=self.hand_number,
            street=self.street,
            winner_seats=winner_seats,
            pot=pot_to_award,
            starting_stacks=dict(self.hand_start_stacks),
            net_changes=net_changes,
            final_stacks=final_stacks,
            hole_cards={player.seat: tuple(player.hole_cards) for player in self.players},
            community_cards=tuple(self.community_cards),
            history=tuple(self.history),
            events=tuple(self.hand_events),
            decisions=tuple(self.hand_decisions),
            showdown=self._showdown_record,
            showdown_text=showdown_text,
        )
        self._latest_result = result
        return result

    def _finish_by_fold(self) -> HandResult:
        active = self._active_seats()
        if len(active) != 1:
            raise RuntimeError("Fold resolution requires exactly one active player.")

        winner_seat = active[0]
        self._record_event(
            "hand_end",
            f"Seat {winner_seat} wins {self.pot} chips by fold",
            seat=winner_seat,
            amount=self.pot,
        )
        return self._award_pot((winner_seat,), showdown_text=None)

    def _finish_by_showdown(self) -> HandResult:
        active = self._active_seats()
        if len(active) != 2:
            raise RuntimeError("Showdown currently expects exactly two active players.")

        seat_a, seat_b = active
        comparison, eval_a, eval_b = compare_hands(
            self.players[seat_a].hole_cards,
            self.players[seat_b].hole_cards,
            self.community_cards,
        )

        if comparison > 0:
            winners = (seat_a,)
            showdown_text = (
                f"Seat {seat_a} wins showdown with {eval_a.name} "
                f"over Seat {seat_b}'s {eval_b.name}"
            )
        elif comparison < 0:
            winners = (seat_b,)
            showdown_text = (
                f"Seat {seat_b} wins showdown with {eval_b.name} "
                f"over Seat {seat_a}'s {eval_a.name}"
            )
        else:
            winners = tuple(sorted(active))
            showdown_text = f"Showdown tie: both players hold {eval_a.name}"

        self._showdown_record = ShowdownRecord(
            board=tuple(self.community_cards),
            seat_to_hole_cards={
                seat_a: tuple(self.players[seat_a].hole_cards),
                seat_b: tuple(self.players[seat_b].hole_cards),
            },
            seat_to_hand_name={
                seat_a: eval_a.name,
                seat_b: eval_b.name,
            },
            winner_seats=winners,
        )
        self._record_event(
            "showdown_reveal",
            f"Showdown board={self.community_cards}, "
            f"Seat {seat_a}={self.players[seat_a].hole_cards} ({eval_a.name}), "
            f"Seat {seat_b}={self.players[seat_b].hole_cards} ({eval_b.name})"
        )
        self._record_event("showdown_result", showdown_text)
        return self._award_pot(winners, showdown_text=showdown_text)

    def _maybe_advance_or_resolve(self) -> HandResult | None:
        while not self.hand_over and not self.pending_to_act:
            active = self._active_seats()
            if len(active) == 1:
                return self._finish_by_fold()

            if self.street == Street.RIVER:
                return self._finish_by_showdown()

            self._deal_next_street()

        return None

    def _format_action(self, seat: int, action: Action, amount: int) -> str:
        position = self.players[seat].position
        if action == Action.FOLD:
            return f"Seat {seat} ({position}) folds"
        if action == Action.CHECK_CALL:
            if amount == 0:
                return f"Seat {seat} ({position}) checks"
            return f"Seat {seat} ({position}) calls {amount}"
        if action == Action.RAISE_HALF_POT:
            return f"Seat {seat} ({position}) raises half pot for {amount}"
        return f"Seat {seat} ({position}) raises full pot for {amount}"

    def step(self, action: Action) -> tuple[DecisionState | None, HandResult | None]:
        if self.hand_over:
            raise RuntimeError("The current hand is already over.")
        if not self.pending_to_act:
            raise RuntimeError("No player is currently pending to act.")

        seat = self.pending_to_act[0]
        state_before = self._build_state(seat)
        legal_actions = self.legal_actions_for(seat)
        if action not in legal_actions:
            raise ValueError(f"Illegal action {action} for seat {seat}.")

        detail = legal_actions[action]
        player = self.players[seat]
        amount_to_call = self._amount_to_call(seat)
        pot_before = self.pot
        stacks_before = self._stack_map()
        self.pending_to_act.pop(0)

        if action == Action.FOLD:
            player.folded = True
            self._record_event(
                "player_action",
                self._format_action(seat, action, 0),
                seat=seat,
                action=action,
                amount=0,
            )
            self.hand_decisions.append(
                DecisionRecord(
                    hand_number=self.hand_number,
                    decision_index=self._decision_index,
                    acting_seat=seat,
                    street=self.street,
                    action=action,
                    action_index=action_to_index(action),
                    amount_to_call=amount_to_call,
                    legal_action_indices=legal_action_indices(state_before.legal_actions),
                    chosen_amount=0,
                    chosen_raise_size=0,
                    pot_before=pot_before,
                    pot_after=self.pot,
                    community_cards=tuple(self.community_cards),
                    hole_cards=tuple(self.players[seat].hole_cards),
                    stacks_before=stacks_before,
                    stacks_after=self._stack_map(),
                    hand_over=True,
                )
            )
            self._decision_index += 1
            result = self._finish_by_fold()
            return None, result

        committed = self._commit(seat, detail.amount)
        self._record_event(
            "player_action",
            self._format_action(seat, action, committed),
            seat=seat,
            action=action,
            amount=committed,
        )

        if action in (Action.RAISE_HALF_POT, Action.RAISE_FULL_POT):
            self.raises_this_street += 1
            self.pending_to_act = [
                other_seat
                for other_seat in self._betting_order()
                if other_seat != seat and not self.players[other_seat].folded and self.players[other_seat].chips > 0
            ]
        elif action == Action.CHECK_CALL and amount_to_call > 0 and self.players[seat].chips == 0:
            self._record_event("all_in", f"Seat {seat} is all-in for the call", seat=seat, amount=committed)

        result = self._maybe_advance_or_resolve()
        self.hand_decisions.append(
            DecisionRecord(
                hand_number=self.hand_number,
                decision_index=self._decision_index,
                acting_seat=seat,
                street=state_before.street,
                action=action,
                action_index=action_to_index(action),
                amount_to_call=amount_to_call,
                legal_action_indices=legal_action_indices(state_before.legal_actions),
                chosen_amount=committed,
                chosen_raise_size=detail.raise_size,
                pot_before=pot_before,
                pot_after=self.pot,
                community_cards=tuple(state_before.community_cards),
                hole_cards=tuple(state_before.hole_cards),
                stacks_before=stacks_before,
                stacks_after=self._stack_map(),
                hand_over=result is not None,
            )
        )
        self._decision_index += 1
        if result is not None:
            return None, result

        if not self.pending_to_act:
            raise RuntimeError("Expected the next actor after step resolution.")
        return self._build_state(self.pending_to_act[0]), None

    def stack_snapshot(self) -> dict[int, int]:
        return {player.seat: player.chips for player in self.players}

    def last_result(self) -> HandResult | None:
        return self._latest_result

    def preview_showdown(self) -> dict[int, str]:
        active = self._active_seats()
        if len(active) != 2 or len(self.community_cards) < 5:
            return {}
        return {seat: evaluate_hand(self.players[seat].hole_cards, self.community_cards).name for seat in active}
