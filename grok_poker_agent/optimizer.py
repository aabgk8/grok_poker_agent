from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime

if __package__ in (None, ""):
    sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent.parent))

from poker_agent_v2.policies import build_policy
from poker_agent_v2.simulation_runner import run_local_match

from .bandit import OpponentAwareUCBStrategyBandit
from .config import XAIConfig
from .evaluation import GrokMatchArtifacts, _build_match_artifacts
from .memory import MemoryBank
from .policy import AdaptiveGrokPolicy
from .prompts import SYSTEM_PROMPT_STYLES
from .strategy import MEMORY_SELECTION_MODES, build_strategy_catalog


@dataclass(frozen=True)
class OptimizationRunArtifacts:
    summary_path: str
    report_path: str
    bandit_snapshot_path: str
    match_artifacts: tuple[GrokMatchArtifacts, ...]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["match_artifacts"] = [artifact.to_dict() for artifact in self.match_artifacts]
        return payload


def _build_optimizer_summary(
    *,
    match_rows: list[dict],
    bandit: OpponentAwareUCBStrategyBandit,
    prompt_styles: list[str],
    memory_modes: list[str],
    opponents: list[str],
    passes: int,
    hands: int,
    live_mode: bool,
) -> dict:
    bandit_snapshot = bandit.snapshot()
    strategy_catalog = {item["key"]: item for item in bandit_snapshot["strategy_catalog"]}
    aggregate_counts: Counter[str] = Counter()
    aggregate_reward_sums: Counter[str] = Counter()

    for context_payload in bandit_snapshot["contexts"].values():
        for arm in context_payload["arms"]:
            aggregate_counts[arm["strategy_key"]] += arm["selection_count"]
            aggregate_reward_sums[arm["strategy_key"]] += arm["reward_sum"]

    strategy_leaderboard = []
    for strategy_key, selection_count in aggregate_counts.items():
        if selection_count <= 0:
            continue
        spec = strategy_catalog[strategy_key]
        strategy_leaderboard.append(
            {
                "strategy_key": strategy_key,
                "prompt_style": spec["prompt_style"],
                "memory_selection_mode": spec["memory_selection_mode"],
                "fallback_policy_kind": spec["fallback_policy_kind"],
                "selection_count": selection_count,
                "average_reward_bb": aggregate_reward_sums[strategy_key] / selection_count,
            }
        )
    strategy_leaderboard.sort(key=lambda item: (item["average_reward_bb"], item["selection_count"]), reverse=True)

    best_strategy_by_opponent = []
    for opponent_kind, payload in sorted(bandit_snapshot["contexts"].items()):
        best_key = payload["best_strategy_key"]
        if best_key is None:
            continue
        spec = strategy_catalog[best_key]
        best_strategy_by_opponent.append(
            {
                "opponent_kind": opponent_kind,
                "strategy_key": best_key,
                "prompt_style": spec["prompt_style"],
                "memory_selection_mode": spec["memory_selection_mode"],
                "fallback_policy_kind": spec["fallback_policy_kind"],
            }
        )

    total_hands = sum(row["hands_played"] for row in match_rows)
    weighted_bb_per_hand = (
        sum(row["hero_bb_per_hand"] * row["hands_played"] for row in match_rows) / total_hands
        if total_hands
        else 0.0
    )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "live_mode": live_mode,
        "passes": passes,
        "hands_per_match": hands,
        "prompt_styles": prompt_styles,
        "memory_modes": memory_modes,
        "opponents": opponents,
        "totals": {
            "matches": len(match_rows),
            "hands_played": total_hands,
            "weighted_average_bb_per_hand": weighted_bb_per_hand,
        },
        "best_strategy_by_opponent": best_strategy_by_opponent,
        "strategy_leaderboard": strategy_leaderboard,
        "bandit_snapshot": bandit_snapshot,
        "matches": match_rows,
    }


def _build_optimizer_report(summary: dict) -> str:
    totals = summary["totals"]
    lines = [
        "# Grok Strategy Optimization Report",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Mode: {'live' if summary['live_mode'] else 'dry-run'}",
        f"- Passes: {summary['passes']}",
        f"- Matches: {totals['matches']}",
        f"- Hands played: {totals['hands_played']}",
        f"- Weighted BB/hand: {totals['weighted_average_bb_per_hand']:+.3f}",
        "",
        "## Strategy Leaderboard",
        "",
        "| Strategy | Prompt | Memory Mode | Fallback | Selections | Avg Reward BB |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]

    for row in summary["strategy_leaderboard"]:
        lines.append(
            "| {strategy_key} | {prompt_style} | {memory_selection_mode} | {fallback_policy_kind} | "
            "{selection_count} | {average_reward_bb:+.3f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Best Strategy By Opponent",
            "",
            "| Opponent | Strategy | Prompt | Memory Mode | Fallback |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary["best_strategy_by_opponent"]:
        lines.append(
            "| {opponent_kind} | {strategy_key} | {prompt_style} | {memory_selection_mode} | {fallback_policy_kind} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Match Results",
            "",
            "| Pass | Opponent | BB/Hand | Net Chips | Strategies Used | Summary |",
            "| ---: | --- | ---: | ---: | --- | --- |",
        ]
    )
    for row in summary["matches"]:
        strategy_counts = ", ".join(
            f"{key}:{value}" for key, value in sorted(row["strategy_usage_counts"].items())
        ) or "none"
        lines.append(
            f"| {row['pass_index']} | {row['opponent_kind']} | {row['hero_bb_per_hand']:+.3f} | "
            f"{row['hero_net_chips']:+d} | {strategy_counts} | `{row['summary_path']}` |"
        )
    return "\n".join(lines) + "\n"


def run_strategy_optimization(
    *,
    opponents: list[str],
    prompt_styles: list[str],
    memory_modes: list[str],
    passes: int,
    hands: int,
    config: XAIConfig,
    output_dir: pathlib.Path,
    seed: int,
    memory_seed_path: pathlib.Path | None = None,
    starting_stack: int = 200,
    small_blind: int = 1,
    big_blind: int = 2,
    verbose: int = 0,
    exploration_c: float = 1.4,
    reward_clip_bb: float = 10.0,
    default_dry_run_policy: str = "heuristic",
) -> OptimizationRunArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    memory_bank = MemoryBank.from_jsonl(memory_seed_path) if memory_seed_path else MemoryBank()
    strategy_catalog = build_strategy_catalog(
        prompt_styles=prompt_styles,
        memory_modes=memory_modes,
        max_memories=config.max_memories,
        default_fallback_policy=default_dry_run_policy,
    )
    bandit = OpponentAwareUCBStrategyBandit(
        strategy_catalog,
        exploration_c=exploration_c,
        reward_clip_bb=reward_clip_bb,
    )

    match_artifacts: list[GrokMatchArtifacts] = []
    match_rows: list[dict] = []

    for pass_index in range(passes):
        pass_output_dir = output_dir / f"pass_{pass_index + 1:02d}"
        pass_output_dir.mkdir(parents=True, exist_ok=True)
        for opponent_index, opponent_kind in enumerate(opponents):
            opponent_name = opponent_kind.replace("_", " ").title()
            hero_seed = seed + pass_index * 10_000 + opponent_index * 1_000
            hero = AdaptiveGrokPolicy(
                name="Adaptive Grok Hero",
                config=config,
                opponent_name=opponent_name,
                opponent_kind=opponent_kind,
                strategy_catalog=strategy_catalog,
                bandit=bandit,
                memory_bank=memory_bank,
                seed=hero_seed,
                big_blind=big_blind,
            )
            opponent = build_policy(opponent_kind, opponent_name, seed=hero_seed + 100)
            match_result = run_local_match(
                hero_policy=hero,
                opponent_policy=opponent,
                num_hands=hands,
                starting_stack=starting_stack,
                small_blind=small_blind,
                big_blind=big_blind,
                seed=hero_seed + 200,
                verbose=verbose,
            )
            artifacts = _build_match_artifacts(
                hero=hero,
                opponent_kind=opponent_kind,
                prompt_style_label="adaptive_bandit",
                match_result=match_result,
                output_dir=pass_output_dir,
            )
            match_artifacts.append(artifacts)
            match_rows.append(
                {
                    "pass_index": pass_index + 1,
                    "opponent_kind": opponent_kind,
                    "hands_played": match_result.hands_played,
                    "hero_net_chips": match_result.hero_net_chips,
                    "hero_bb_per_hand": match_result.hero_bb_per_hand,
                    "strategy_usage_counts": artifacts.strategy_usage_counts,
                    "summary_path": artifacts.summary_path,
                    "strategy_selection_log_path": artifacts.strategy_selection_log_path,
                }
            )

    bandit_snapshot_path = output_dir / "bandit_snapshot.json"
    bandit.write_json(bandit_snapshot_path)

    summary = _build_optimizer_summary(
        match_rows=match_rows,
        bandit=bandit,
        prompt_styles=prompt_styles,
        memory_modes=memory_modes,
        opponents=opponents,
        passes=passes,
        hands=hands,
        live_mode=config.live_mode,
    )
    summary_path = output_dir / "optimization_summary.json"
    report_path = output_dir / "optimization_report.md"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(_build_optimizer_report(summary), encoding="utf-8")

    return OptimizationRunArtifacts(
        summary_path=str(summary_path),
        report_path=str(report_path),
        bandit_snapshot_path=str(bandit_snapshot_path),
        match_artifacts=tuple(match_artifacts),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adaptive prompt-strategy optimization around the Grok poker agent.")
    parser.add_argument("--opponents", nargs="+", default=["random", "intermediate", "advanced"])
    parser.add_argument("--prompt-styles", nargs="+", default=["baseline", "concise", "exploit"])
    parser.add_argument("--memory-modes", nargs="+", default=["balanced", "recent", "positive", "mistake_avoidance"])
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--hands", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starting-stack", type=int, default=200)
    parser.add_argument("--small-blind", type=int, default=1)
    parser.add_argument("--big-blind", type=int, default=2)
    parser.add_argument("--max-memories", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--conversation-id", default=None)
    parser.add_argument("--use-previous-response-id", action="store_true")
    parser.add_argument("--max-live-decisions", type=int, default=None)
    parser.add_argument("--max-history-lines", type=int, default=6)
    parser.add_argument("--max-output-tokens", type=int, default=200)
    parser.add_argument("--request-retries", type=int, default=1)
    parser.add_argument("--retry-backoff-seconds", type=float, default=1.0)
    parser.add_argument("--memory-path", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default="optimization_outputs")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--exploration-c", type=float, default=1.4)
    parser.add_argument("--reward-clip-bb", type=float, default=10.0)
    parser.add_argument("--default-dry-run-policy", default="heuristic")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    prompt_styles = list(dict.fromkeys(args.prompt_styles))
    memory_modes = list(dict.fromkeys(args.memory_modes))
    opponents = list(dict.fromkeys(args.opponents))

    unknown_prompt_styles = [style for style in prompt_styles if style not in SYSTEM_PROMPT_STYLES]
    if unknown_prompt_styles:
        parser.error(
            f"Unknown prompt style(s): {', '.join(unknown_prompt_styles)}. "
            f"Choose from: {', '.join(sorted(SYSTEM_PROMPT_STYLES))}."
        )
    unknown_memory_modes = [mode for mode in memory_modes if mode not in MEMORY_SELECTION_MODES]
    if unknown_memory_modes:
        parser.error(
            f"Unknown memory mode(s): {', '.join(unknown_memory_modes)}. "
            f"Choose from: {', '.join(MEMORY_SELECTION_MODES)}."
        )

    config = XAIConfig.from_env(
        model=args.model,
        prompt_style=prompt_styles[0],
        max_memories=args.max_memories,
        temperature=args.temperature,
        timeout_seconds=args.timeout_seconds,
        live_mode=args.live,
        conversation_id=args.conversation_id,
        use_previous_response_id=args.use_previous_response_id,
        max_live_decisions=args.max_live_decisions,
        max_history_lines=args.max_history_lines,
        max_output_tokens=args.max_output_tokens,
        request_retries=args.request_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
    )
    if args.live:
        config.require_live_ready()

    output_dir = pathlib.Path(args.output_dir)
    memory_path = pathlib.Path(args.memory_path) if args.memory_path else None
    if memory_path is not None and not memory_path.exists():
        parser.error(f"Memory seed path does not exist: {memory_path}")

    print(
        f"Running adaptive strategy optimization in {'live' if args.live else 'dry-run'} mode "
        f"for {args.passes} passes across {', '.join(opponents)}."
    )
    artifacts = run_strategy_optimization(
        opponents=opponents,
        prompt_styles=prompt_styles,
        memory_modes=memory_modes,
        passes=args.passes,
        hands=args.hands,
        config=config,
        output_dir=output_dir,
        seed=args.seed,
        memory_seed_path=memory_path,
        starting_stack=args.starting_stack,
        small_blind=args.small_blind,
        big_blind=args.big_blind,
        verbose=args.verbose,
        exploration_c=args.exploration_c,
        reward_clip_bb=args.reward_clip_bb,
        default_dry_run_policy=args.default_dry_run_policy,
    )
    print(f"Bandit snapshot: {artifacts.bandit_snapshot_path}")
    print(f"Summary: {artifacts.summary_path}")
    print(f"Report: {artifacts.report_path}")


if __name__ == "__main__":
    main()
