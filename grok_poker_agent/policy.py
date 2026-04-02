from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from poker_agent_v2.enums import Action
from poker_agent_v2.models import DecisionState, HandResult
from poker_agent_v2.policies import Policy, build_policy

from .bandit import OpponentAwareUCBStrategyBandit
from .client import XAIModelClient
from .config import XAIConfig
from .memory import MemoryBank, memory_example_from_decision_log
from .opponent_tracking import OpponentTracker
from .prompts import build_prompt_messages, parse_action_response_details
from .strategy import PromptStrategySpec
from .types import GrokDecisionLog, StrategySelectionLog


@dataclass(frozen=True)
class _DecisionStrategy:
    key: str
    prompt_style: str
    memory_selection_mode: str
    max_memories: int
    fallback_policy: Policy


@dataclass
class _PendingDecision:
    seat: int
    log: GrokDecisionLog


class GrokPolicy(Policy):
    def __init__(
        self,
        *,
        name: str,
        config: XAIConfig,
        opponent_name: str,
        dry_run_policy_kind: str = "heuristic",
        memory_bank: MemoryBank | None = None,
        seed: int | None = None,
        big_blind: int = 2,
        strategy_key: str | None = None,
        memory_selection_mode: str = "balanced",
        surrogate_memory_delta: float = 0.75,
    ) -> None:
        super().__init__(name=name)
        self.config = config
        self.opponent_name = opponent_name
        self.big_blind = big_blind
        self.strategy_key = strategy_key or config.prompt_style
        self.memory_selection_mode = memory_selection_mode
        self.surrogate_memory_delta = surrogate_memory_delta
        self.memory_bank = memory_bank or MemoryBank()
        self.client = XAIModelClient(config) if config.live_mode else None
        self.fallback_policy = build_policy(dry_run_policy_kind, f"{name} Fallback", seed=seed)
        self.opponent_tracker = OpponentTracker(opponent_name=opponent_name)
        self.decision_logs: list[GrokDecisionLog] = []
        self.strategy_selection_logs: list[StrategySelectionLog] = []
        self._pending_by_hand: dict[int, list[_PendingDecision]] = {}
        self.session_id = config.conversation_id or uuid4().hex
        self.previous_response_id: str | None = None
        self.live_decisions_used = 0
        self.api_failures = 0

    def _resolve_strategy(self, state: DecisionState) -> _DecisionStrategy:
        return _DecisionStrategy(
            key=self.strategy_key,
            prompt_style=self.config.prompt_style,
            memory_selection_mode=self.memory_selection_mode,
            max_memories=self.config.max_memories,
            fallback_policy=self.fallback_policy,
        )

    def _safe_action(self, action: Action, state: DecisionState) -> Action:
        if action in state.legal_actions:
            return action
        if Action.CHECK_CALL in state.legal_actions:
            return Action.CHECK_CALL
        if Action.FOLD in state.legal_actions:
            return Action.FOLD
        return next(iter(state.legal_actions))

    def _select_fallback_action(
        self,
        state: DecisionState,
        strategy: _DecisionStrategy,
        retrieved_memories,
    ) -> tuple[Action, str]:
        base_action = self._safe_action(strategy.fallback_policy.select_action(state), state)
        legal_map = {action.value: action for action in state.legal_actions}
        action_totals: dict[Action, float] = {}
        action_counts: dict[Action, int] = {}
        for memory in retrieved_memories:
            action = legal_map.get(memory.chosen_action)
            if action is None:
                continue
            action_totals[action] = action_totals.get(action, 0.0) + memory.outcome_bb
            action_counts[action] = action_counts.get(action, 0) + 1

        if not action_counts:
            return base_action, "policy"

        def score(action: Action) -> float:
            count = action_counts.get(action, 0)
            if count <= 0:
                return 0.0
            return (action_totals[action] / count) + 0.10 * min(count, 3)

        best_action = max(action_counts, key=score)
        best_score = score(best_action)
        base_score = score(base_action)
        if best_action != base_action and best_score >= max(0.50, base_score + self.surrogate_memory_delta):
            return best_action, "memory_guided"
        return base_action, "policy"

    def select_action(self, state: DecisionState) -> Action:
        strategy = self._resolve_strategy(state)
        retrieved = self.memory_bank.retrieve(
            state,
            limit=strategy.max_memories,
            selection_mode=strategy.memory_selection_mode,
        )
        opponent_summary = self.opponent_tracker.snapshot().to_text()
        messages = build_prompt_messages(
            state,
            opponent_name=self.opponent_name,
            prompt_style=strategy.prompt_style,
            retrieved_memories=retrieved,
            opponent_summary_text=opponent_summary,
            max_history_lines=self.config.max_history_lines,
        )
        prompt_text = "\n\n".join(
            f"[{message['role']}]\n{message['content']}" for message in messages
        )

        raw_response = None
        parsed_response = None
        model_response = None
        fallback_reason = "dry_run"
        fallback_action_source = None
        live_decision_index = None
        if self.config.live_mode and (
            self.config.max_live_decisions is None or self.live_decisions_used < self.config.max_live_decisions
        ):
            try:
                assert self.client is not None
                self.live_decisions_used += 1
                live_decision_index = self.live_decisions_used
                model_response = self.client.generate_text(
                    messages,
                    conversation_id=self.session_id,
                    previous_response_id=self.previous_response_id if self.config.use_previous_response_id else None,
                )
                raw_response = model_response.text
                parsed_response = parse_action_response_details(raw_response, tuple(state.legal_actions.keys()))
                if parsed_response is not None and self.config.use_previous_response_id:
                    self.previous_response_id = model_response.response_id
                fallback_reason = "parse_failure" if parsed_response is None else "none"
            except Exception as exc:
                self.api_failures += 1
                raw_response = f"ERROR: {type(exc).__name__}: {exc}"
                fallback_reason = "api_error"
        elif self.config.live_mode:
            fallback_reason = "budget_exhausted"

        used_fallback = parsed_response is None
        if parsed_response is not None:
            chosen_action = parsed_response.action
        else:
            chosen_action, fallback_action_source = self._select_fallback_action(state, strategy, retrieved)

        log = GrokDecisionLog(
            hand_number=state.hand_number,
            street=state.street.value,
            opponent_name=self.opponent_name,
            live_mode=self.config.live_mode,
            prompt_style=strategy.prompt_style,
            strategy_key=strategy.key,
            memory_selection_mode=strategy.memory_selection_mode,
            legal_actions=[action.value for action in state.legal_actions],
            chosen_action=chosen_action.value,
            parsed_action=parsed_response.action.value if parsed_response else None,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            fallback_policy=strategy.fallback_policy.name,
            amount_to_call=state.amount_to_call,
            pot=state.pot,
            hole_cards=list(state.hole_cards),
            community_cards=list(state.community_cards),
            fallback_action_source=fallback_action_source,
            opponent_summary_text=opponent_summary,
            retrieved_memory_ids=[memory.memory_id for memory in retrieved],
            prompt_text=prompt_text,
            raw_response=raw_response,
            response_action_text=parsed_response.raw_action_text if parsed_response else None,
            response_confidence=parsed_response.confidence if parsed_response else None,
            response_rationale=parsed_response.rationale if parsed_response else None,
            parse_mode=parsed_response.parse_mode if parsed_response else None,
            api_response_id=model_response.response_id if model_response else None,
            api_transport=model_response.transport if model_response else None,
            input_tokens=model_response.input_tokens if model_response else None,
            output_tokens=model_response.output_tokens if model_response else None,
            cached_tokens=model_response.cached_tokens if model_response else None,
            live_decision_index=live_decision_index,
        )
        self.decision_logs.append(log)
        self._pending_by_hand.setdefault(state.hand_number, []).append(
            _PendingDecision(seat=state.acting_seat, log=log)
        )
        return chosen_action

    def _on_hand_resolved(self, result: HandResult, seat: int, reward_bb: float) -> None:
        return None

    def on_hand_end(self, result: HandResult, seat: int) -> None:
        reward_bb = result.net_changes[seat] / float(self.big_blind)
        self.opponent_tracker.record_hand_result(result, hero_seat=seat, big_blind=self.big_blind)
        pending = self._pending_by_hand.pop(result.hand_number, [])
        for item in pending:
            if item.seat != seat:
                continue
            item.log.final_outcome_bb = reward_bb
            self.memory_bank.add(memory_example_from_decision_log(item.log))
        self._on_hand_resolved(result, seat, reward_bb)


class AdaptiveGrokPolicy(GrokPolicy):
    def __init__(
        self,
        *,
        name: str,
        config: XAIConfig,
        opponent_name: str,
        opponent_kind: str,
        strategy_catalog: list[PromptStrategySpec],
        bandit: OpponentAwareUCBStrategyBandit,
        memory_bank: MemoryBank | None = None,
        seed: int | None = None,
        big_blind: int = 2,
        surrogate_memory_delta: float = 0.75,
    ) -> None:
        if not strategy_catalog:
            raise ValueError("AdaptiveGrokPolicy requires at least one strategy.")

        first_strategy = strategy_catalog[0]
        super().__init__(
            name=name,
            config=config,
            opponent_name=opponent_name,
            dry_run_policy_kind=first_strategy.fallback_policy_kind,
            memory_bank=memory_bank,
            seed=seed,
            big_blind=big_blind,
            strategy_key="adaptive_bandit",
            memory_selection_mode=first_strategy.memory_selection_mode,
            surrogate_memory_delta=surrogate_memory_delta,
        )
        self.bandit = bandit
        self.bandit_context = opponent_kind
        self.strategy_catalog = {strategy.key: strategy for strategy in strategy_catalog}
        self.strategy_order = [strategy.key for strategy in strategy_catalog]
        self._strategy_by_hand: dict[int, PromptStrategySpec] = {}
        self._fallback_by_strategy: dict[str, Policy] = {}
        for index, strategy in enumerate(strategy_catalog):
            strategy_seed = None if seed is None else seed + 10_000 + index * 37
            self._fallback_by_strategy[strategy.key] = build_policy(
                strategy.fallback_policy_kind,
                f"{name} {strategy.key} Fallback",
                seed=strategy_seed,
            )

    def _resolve_strategy(self, state: DecisionState) -> _DecisionStrategy:
        strategy = self._strategy_by_hand.get(state.hand_number)
        if strategy is None:
            strategy = self.bandit.choose_strategy(self.bandit_context)
            self._strategy_by_hand[state.hand_number] = strategy
            stats_before = self.bandit.get_stats(self.bandit_context, strategy.key)
            self.strategy_selection_logs.append(
                StrategySelectionLog(
                    hand_number=state.hand_number,
                    opponent_name=self.opponent_name,
                    bandit_context=self.bandit_context,
                    strategy_key=strategy.key,
                    prompt_style=strategy.prompt_style,
                    memory_selection_mode=strategy.memory_selection_mode,
                    fallback_policy=strategy.fallback_policy_kind,
                    selection_count_before=stats_before.selection_count,
                    average_reward_before=stats_before.average_reward,
                )
            )
        return _DecisionStrategy(
            key=strategy.key,
            prompt_style=strategy.prompt_style,
            memory_selection_mode=strategy.memory_selection_mode,
            max_memories=strategy.max_memories or self.config.max_memories,
            fallback_policy=self._fallback_by_strategy[strategy.key],
        )

    def _on_hand_resolved(self, result: HandResult, seat: int, reward_bb: float) -> None:
        strategy = self._strategy_by_hand.pop(result.hand_number, None)
        if strategy is None:
            return
        updated = self.bandit.update(self.bandit_context, strategy.key, reward_bb)
        for log in reversed(self.strategy_selection_logs):
            if log.hand_number != result.hand_number:
                continue
            if log.reward_bb is not None:
                continue
            log.reward_bb = reward_bb
            log.selection_count_after = updated.selection_count
            log.average_reward_after = updated.average_reward
            break
