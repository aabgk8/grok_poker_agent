from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .strategy import PromptStrategySpec


@dataclass(frozen=True)
class BanditArmStats:
    context: str
    strategy_key: str
    selection_count: int = 0
    reward_sum: float = 0.0
    average_reward: float = 0.0
    last_reward: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class OpponentAwareUCBStrategyBandit:
    def __init__(
        self,
        strategies: list[PromptStrategySpec],
        *,
        exploration_c: float = 1.4,
        reward_clip_bb: float = 10.0,
    ) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required.")
        self.strategies = {strategy.key: strategy for strategy in strategies}
        self.strategy_order = [strategy.key for strategy in strategies]
        self.exploration_c = exploration_c
        self.reward_clip_bb = reward_clip_bb
        self._stats_by_context: dict[str, dict[str, BanditArmStats]] = defaultdict(dict)

    def _ensure_context(self, context: str) -> dict[str, BanditArmStats]:
        stats = self._stats_by_context[context]
        for strategy_key in self.strategy_order:
            if strategy_key not in stats:
                stats[strategy_key] = BanditArmStats(context=context, strategy_key=strategy_key)
        return stats

    def get_stats(self, context: str, strategy_key: str) -> BanditArmStats:
        return self._ensure_context(context)[strategy_key]

    def choose_strategy(self, context: str) -> PromptStrategySpec:
        stats = self._ensure_context(context)
        for strategy_key in self.strategy_order:
            if stats[strategy_key].selection_count == 0:
                return self.strategies[strategy_key]

        total_count = sum(item.selection_count for item in stats.values())
        scored = []
        for strategy_key in self.strategy_order:
            arm = stats[strategy_key]
            bonus = self.exploration_c * math.sqrt(math.log(max(2, total_count)) / arm.selection_count)
            scored.append((arm.average_reward + bonus, -arm.selection_count, strategy_key))
        scored.sort(reverse=True)
        return self.strategies[scored[0][2]]

    def update(self, context: str, strategy_key: str, reward_bb: float) -> BanditArmStats:
        stats = self._ensure_context(context)
        current = stats[strategy_key]
        clipped_reward = max(-self.reward_clip_bb, min(self.reward_clip_bb, reward_bb))
        new_count = current.selection_count + 1
        new_sum = current.reward_sum + clipped_reward
        updated = BanditArmStats(
            context=context,
            strategy_key=strategy_key,
            selection_count=new_count,
            reward_sum=new_sum,
            average_reward=new_sum / new_count,
            last_reward=clipped_reward,
        )
        stats[strategy_key] = updated
        return updated

    def best_strategy(self, context: str) -> PromptStrategySpec:
        stats = self._ensure_context(context)
        ranked = sorted(
            (stats[key] for key in self.strategy_order),
            key=lambda item: (item.average_reward, item.selection_count),
            reverse=True,
        )
        return self.strategies[ranked[0].strategy_key]

    def snapshot(self) -> dict:
        contexts = {}
        for context in sorted(self._stats_by_context):
            stats = self._ensure_context(context)
            ranked = sorted(
                (stats[key] for key in self.strategy_order),
                key=lambda item: (item.average_reward, item.selection_count),
                reverse=True,
            )
            contexts[context] = {
                "best_strategy_key": ranked[0].strategy_key if ranked else None,
                "arms": [item.to_dict() for item in ranked],
            }
        return {
            "exploration_c": self.exploration_c,
            "reward_clip_bb": self.reward_clip_bb,
            "strategy_catalog": [self.strategies[key].to_dict() for key in self.strategy_order],
            "contexts": contexts,
        }

    def write_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
        return path
