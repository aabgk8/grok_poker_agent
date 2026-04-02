from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from collections import Counter
from statistics import mean
from pathlib import Path

from poker_agent_v2.policies import build_policy
from poker_agent_v2.simulation_runner import MatchResult, run_local_match

from .config import XAIConfig
from .logging_utils import write_jsonl
from .memory import MemoryBank
from .opponent_tracking import OpponentSummary
from .policy import GrokPolicy


def _safe_label(text: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in text.lower())
    return cleaned.strip("_") or "match"


@dataclass(frozen=True)
class GrokMatchArtifacts:
    opponent_kind: str
    prompt_style: str
    match_result: MatchResult
    decision_log_path: str
    memory_snapshot_path: str
    summary_path: str
    decision_count: int
    fallback_rate: float
    parse_success_rate: float
    live_decisions_used: int
    api_failures: int
    average_confidence: float | None
    average_input_tokens: float | None
    average_output_tokens: float | None
    average_cached_tokens: float | None
    total_input_tokens: int
    total_output_tokens: int
    total_cached_tokens: int
    fallback_reason_counts: dict[str, int]
    opponent_summary: OpponentSummary
    strategy_selection_log_path: str | None = None
    strategy_usage_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["match_result"] = {
            "hands_played": self.match_result.hands_played,
            "hero_final_stack": self.match_result.hero_final_stack,
            "opponent_final_stack": self.match_result.opponent_final_stack,
            "hero_net_chips": self.match_result.hero_net_chips,
            "hero_bb_per_hand": self.match_result.hero_bb_per_hand,
        }
        return payload


def _build_match_artifacts(
    *,
    hero,
    opponent_kind: str,
    prompt_style_label: str,
    match_result: MatchResult,
    output_dir: Path,
) -> GrokMatchArtifacts:
    label = _safe_label(opponent_kind)
    decision_log_path = output_dir / f"{label}_decision_logs.jsonl"
    memory_snapshot_path = output_dir / f"{label}_memory_snapshot.jsonl"
    summary_path = output_dir / f"{label}_summary.json"

    write_jsonl(hero.decision_logs, decision_log_path)
    hero.memory_bank.write_jsonl(memory_snapshot_path)

    strategy_selection_log_path = None
    strategy_usage_counts: dict[str, int] = {}
    strategy_logs = getattr(hero, "strategy_selection_logs", None)
    if strategy_logs:
        path = output_dir / f"{label}_strategy_selection_logs.jsonl"
        write_jsonl(strategy_logs, path)
        strategy_selection_log_path = str(path)
        strategy_usage_counts = dict(Counter(log.strategy_key for log in strategy_logs))

    input_token_values = [log.input_tokens for log in hero.decision_logs if log.input_tokens is not None]
    output_token_values = [log.output_tokens for log in hero.decision_logs if log.output_tokens is not None]
    cached_token_values = [log.cached_tokens for log in hero.decision_logs if log.cached_tokens is not None]
    confidence_values = [log.response_confidence for log in hero.decision_logs if log.response_confidence is not None]
    fallback_reason_counts = Counter(log.fallback_reason for log in hero.decision_logs)
    fallback_rate = (
        sum(1 for log in hero.decision_logs if log.used_fallback) / len(hero.decision_logs)
        if hero.decision_logs
        else 0.0
    )
    parse_success_rate = (
        sum(1 for log in hero.decision_logs if log.parsed_action is not None) / len(hero.decision_logs)
        if hero.decision_logs
        else 0.0
    )

    artifacts = GrokMatchArtifacts(
        opponent_kind=opponent_kind,
        prompt_style=prompt_style_label,
        match_result=match_result,
        decision_log_path=str(decision_log_path),
        memory_snapshot_path=str(memory_snapshot_path),
        summary_path=str(summary_path),
        decision_count=len(hero.decision_logs),
        fallback_rate=fallback_rate,
        parse_success_rate=parse_success_rate,
        live_decisions_used=hero.live_decisions_used,
        api_failures=hero.api_failures,
        average_confidence=mean(confidence_values) if confidence_values else None,
        average_input_tokens=mean(input_token_values) if input_token_values else None,
        average_output_tokens=mean(output_token_values) if output_token_values else None,
        average_cached_tokens=mean(cached_token_values) if cached_token_values else None,
        total_input_tokens=sum(input_token_values),
        total_output_tokens=sum(output_token_values),
        total_cached_tokens=sum(cached_token_values),
        fallback_reason_counts=dict(fallback_reason_counts),
        opponent_summary=hero.opponent_tracker.snapshot(),
        strategy_selection_log_path=strategy_selection_log_path,
        strategy_usage_counts=strategy_usage_counts,
    )
    summary_path.write_text(json.dumps(artifacts.to_dict(), indent=2), encoding="utf-8")
    return artifacts


def run_grok_match(
    *,
    opponent_kind: str,
    config: XAIConfig,
    output_dir: Path,
    hands: int = 50,
    seed: int = 42,
    dry_run_policy_kind: str = "heuristic",
    memory_seed_path: Path | None = None,
    starting_stack: int = 200,
    small_blind: int = 1,
    big_blind: int = 2,
    verbose: int = 0,
) -> GrokMatchArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    memory_bank = MemoryBank.from_jsonl(memory_seed_path) if memory_seed_path else MemoryBank()
    opponent_name = opponent_kind.replace("_", " ").title()
    hero = GrokPolicy(
        name="Grok Hero",
        config=config,
        opponent_name=opponent_name,
        dry_run_policy_kind=dry_run_policy_kind,
        memory_bank=memory_bank,
        seed=seed,
        big_blind=big_blind,
    )
    opponent = build_policy(opponent_kind, opponent_name, seed=seed + 1_000)
    match_result = run_local_match(
        hero_policy=hero,
        opponent_policy=opponent,
        num_hands=hands,
        starting_stack=starting_stack,
        small_blind=small_blind,
        big_blind=big_blind,
        seed=seed + 2_000,
        verbose=verbose,
    )

    return _build_match_artifacts(
        hero=hero,
        opponent_kind=opponent_kind,
        prompt_style_label=config.prompt_style,
        match_result=match_result,
        output_dir=output_dir,
    )
