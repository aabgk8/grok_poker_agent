from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field

from poker_agent_v2.enums import Action
from poker_agent_v2.models import HandResult


@dataclass(frozen=True)
class OpponentSummary:
    opponent_name: str
    total_decisions: int
    fold_rate: float
    call_rate: float
    raise_rate: float
    preflop_raise_rate: float
    postflop_raise_rate: float
    showdowns_seen: int
    recent_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)

    def to_text(self) -> str:
        recent = " | ".join(self.recent_notes) if self.recent_notes else "No recent notes yet."
        return (
            f"{self.opponent_name}: decisions={self.total_decisions}, "
            f"fold_rate={self.fold_rate:.2f}, call_rate={self.call_rate:.2f}, raise_rate={self.raise_rate:.2f}, "
            f"preflop_raise_rate={self.preflop_raise_rate:.2f}, postflop_raise_rate={self.postflop_raise_rate:.2f}, "
            f"showdowns_seen={self.showdowns_seen}. Recent: {recent}"
        )


@dataclass
class OpponentTracker:
    opponent_name: str
    recent_limit: int = 6
    action_counts: Counter[str] = field(default_factory=Counter)
    street_raise_counts: Counter[str] = field(default_factory=Counter)
    street_counts: Counter[str] = field(default_factory=Counter)
    showdowns_seen: int = 0
    recent_notes: deque[str] = field(default_factory=deque)

    def record_hand_result(self, result: HandResult, *, hero_seat: int, big_blind: int) -> None:
        opponent_seat = 1 - hero_seat
        opponent_decisions = [decision for decision in result.decisions if decision.acting_seat == opponent_seat]
        if not opponent_decisions:
            return

        if result.showdown is not None:
            self.showdowns_seen += 1

        for decision in opponent_decisions:
            street = decision.street.value
            self.street_counts[street] += 1
            if decision.action == Action.FOLD:
                self.action_counts["fold"] += 1
            elif decision.action == Action.CHECK_CALL:
                self.action_counts["call"] += 1
            else:
                self.action_counts["raise"] += 1
                self.street_raise_counts[street] += 1

        last_decision = opponent_decisions[-1]
        opponent_result_bb = result.net_changes[opponent_seat] / float(big_blind)
        self.recent_notes.append(
            f"hand {result.hand_number}: {last_decision.street.value} {last_decision.action.value}, result {opponent_result_bb:+.1f} BB"
        )
        while len(self.recent_notes) > self.recent_limit:
            self.recent_notes.popleft()

    def snapshot(self) -> OpponentSummary:
        total = sum(self.action_counts.values())
        total_preflop = self.street_counts["preflop"]
        total_postflop = max(0, total - total_preflop)
        return OpponentSummary(
            opponent_name=self.opponent_name,
            total_decisions=total,
            fold_rate=(self.action_counts["fold"] / total) if total else 0.0,
            call_rate=(self.action_counts["call"] / total) if total else 0.0,
            raise_rate=(self.action_counts["raise"] / total) if total else 0.0,
            preflop_raise_rate=(self.street_raise_counts["preflop"] / total_preflop) if total_preflop else 0.0,
            postflop_raise_rate=(
                (sum(value for street, value in self.street_raise_counts.items() if street != "preflop") / total_postflop)
                if total_postflop
                else 0.0
            ),
            showdowns_seen=self.showdowns_seen,
            recent_notes=tuple(self.recent_notes),
        )
