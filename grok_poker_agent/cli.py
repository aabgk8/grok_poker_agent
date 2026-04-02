from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace

if __package__ in (None, ""):
    sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent.parent))

from .analysis import build_run_report_markdown, build_run_summary
from .config import XAIConfig
from .evaluation import run_grok_match
from .prompts import SYSTEM_PROMPT_STYLES


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Grok poker agent against local benchmark opponents.")
    parser.add_argument("--opponents", nargs="+", default=["random", "intermediate", "advanced"])
    parser.add_argument("--prompt-styles", nargs="+", default=["baseline"])
    parser.add_argument("--hands", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starting-stack", type=int, default=200)
    parser.add_argument("--small-blind", type=int, default=1)
    parser.add_argument("--big-blind", type=int, default=2)
    parser.add_argument("--prompt-style", default="baseline")
    parser.add_argument("--dry-run-policy", default="heuristic")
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
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    prompt_styles = list(dict.fromkeys(args.prompt_styles))
    if prompt_styles == ["baseline"] and args.prompt_style != "baseline":
        prompt_styles = [args.prompt_style]

    unknown_styles = [style for style in prompt_styles if style not in SYSTEM_PROMPT_STYLES]
    if unknown_styles:
        parser.error(
            f"Unknown prompt style(s): {', '.join(unknown_styles)}. "
            f"Choose from: {', '.join(sorted(SYSTEM_PROMPT_STYLES))}."
        )

    opponents = list(dict.fromkeys(args.opponents))

    config = XAIConfig.from_env(
        model=args.model,
        prompt_style=args.prompt_style,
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
        f"Running Grok poker agent in {'live' if args.live else 'dry-run'} mode "
        f"against {', '.join(opponents)} with prompt styles {', '.join(prompt_styles)}."
    )
    all_artifacts = []
    for style_index, prompt_style in enumerate(prompt_styles):
        style_output_dir = output_dir / prompt_style
        style_config = replace(config, prompt_style=prompt_style)
        for opponent_index, opponent_kind in enumerate(opponents):
            artifacts = run_grok_match(
                opponent_kind=opponent_kind,
                config=style_config,
                output_dir=style_output_dir,
                hands=args.hands,
                seed=args.seed + style_index * 1_000 + opponent_index * 100,
                dry_run_policy_kind=args.dry_run_policy,
                memory_seed_path=memory_path,
                starting_stack=args.starting_stack,
                small_blind=args.small_blind,
                big_blind=args.big_blind,
                verbose=args.verbose,
            )
            all_artifacts.append(artifacts)
            print(
                f"{prompt_style}/{opponent_kind}: hands={artifacts.match_result.hands_played}, "
                f"hero_net={artifacts.match_result.hero_net_chips}, "
                f"hero_bb_per_hand={artifacts.match_result.hero_bb_per_hand:.3f}, "
                f"fallback_rate={artifacts.fallback_rate:.2f}"
            )
            print(f"  logs: {artifacts.decision_log_path}")
            print(f"  summary: {artifacts.summary_path}")

    run_summary = build_run_summary(
        all_artifacts,
        live_mode=args.live,
        hands_requested=args.hands,
        prompt_styles=prompt_styles,
        opponents=opponents,
    )
    summary_path = output_dir / "run_summary.json"
    report_path = output_dir / "run_report.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    report_path.write_text(build_run_report_markdown(run_summary), encoding="utf-8")
    print(f"Run summary: {summary_path}")
    print(f"Run report: {report_path}")
    if run_summary["prompt_style_leaderboard"]:
        best_style = run_summary["prompt_style_leaderboard"][0]
        print(
            f"Best prompt style so far: {best_style['prompt_style']} "
            f"({best_style['average_bb_per_hand']:+.3f} BB/hand)"
        )
