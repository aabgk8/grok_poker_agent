from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from statistics import mean
from typing import Iterable

from .evaluation import GrokMatchArtifacts


def _mean_or_none(values: list[float | int]) -> float | None:
    return mean(values) if values else None


def _artifact_row(artifact: GrokMatchArtifacts) -> dict:
    return {
        "prompt_style": artifact.prompt_style,
        "opponent_kind": artifact.opponent_kind,
        "hands_played": artifact.match_result.hands_played,
        "hero_bb_per_hand": artifact.match_result.hero_bb_per_hand,
        "hero_net_chips": artifact.match_result.hero_net_chips,
        "decision_count": artifact.decision_count,
        "fallback_rate": artifact.fallback_rate,
        "parse_success_rate": artifact.parse_success_rate,
        "live_decisions_used": artifact.live_decisions_used,
        "api_failures": artifact.api_failures,
        "average_confidence": artifact.average_confidence,
        "average_input_tokens": artifact.average_input_tokens,
        "average_output_tokens": artifact.average_output_tokens,
        "average_cached_tokens": artifact.average_cached_tokens,
        "total_input_tokens": artifact.total_input_tokens,
        "total_output_tokens": artifact.total_output_tokens,
        "total_cached_tokens": artifact.total_cached_tokens,
        "summary_path": artifact.summary_path,
        "decision_log_path": artifact.decision_log_path,
        "memory_snapshot_path": artifact.memory_snapshot_path,
    }


def _aggregate_group(rows: list[dict], key_name: str, key_value: str) -> dict:
    return {
        key_name: key_value,
        "matches": len(rows),
        "hands_played": sum(row["hands_played"] for row in rows),
        "average_bb_per_hand": mean(row["hero_bb_per_hand"] for row in rows),
        "average_net_chips": mean(row["hero_net_chips"] for row in rows),
        "average_fallback_rate": mean(row["fallback_rate"] for row in rows),
        "average_parse_success_rate": mean(row["parse_success_rate"] for row in rows),
        "average_confidence": _mean_or_none(
            [row["average_confidence"] for row in rows if row["average_confidence"] is not None]
        ),
        "live_decisions_used": sum(row["live_decisions_used"] for row in rows),
        "api_failures": sum(row["api_failures"] for row in rows),
        "total_input_tokens": sum(row["total_input_tokens"] for row in rows),
        "total_output_tokens": sum(row["total_output_tokens"] for row in rows),
        "total_cached_tokens": sum(row["total_cached_tokens"] for row in rows),
    }


def build_run_summary(
    artifacts: Iterable[GrokMatchArtifacts],
    *,
    live_mode: bool,
    hands_requested: int,
    prompt_styles: list[str],
    opponents: list[str],
) -> dict:
    artifact_list = list(artifacts)
    rows = [_artifact_row(artifact) for artifact in artifact_list]

    by_prompt_style: dict[str, list[dict]] = defaultdict(list)
    by_opponent: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_prompt_style[row["prompt_style"]].append(row)
        by_opponent[row["opponent_kind"]].append(row)

    prompt_style_leaderboard = sorted(
        (_aggregate_group(group_rows, "prompt_style", prompt_style) for prompt_style, group_rows in by_prompt_style.items()),
        key=lambda item: item["average_bb_per_hand"],
        reverse=True,
    )
    opponent_breakdown = sorted(
        (_aggregate_group(group_rows, "opponent_kind", opponent_kind) for opponent_kind, group_rows in by_opponent.items()),
        key=lambda item: item["opponent_kind"],
    )

    best_prompt_style_by_opponent = []
    for opponent_kind, group_rows in sorted(by_opponent.items()):
        best_row = max(group_rows, key=lambda item: item["hero_bb_per_hand"])
        best_prompt_style_by_opponent.append(
            {
                "opponent_kind": opponent_kind,
                "prompt_style": best_row["prompt_style"],
                "hero_bb_per_hand": best_row["hero_bb_per_hand"],
                "summary_path": best_row["summary_path"],
            }
        )

    total_hands_played = sum(row["hands_played"] for row in rows)
    weighted_average_bb_per_hand = (
        sum(row["hero_bb_per_hand"] * row["hands_played"] for row in rows) / total_hands_played
        if total_hands_played
        else 0.0
    )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "live_mode": live_mode,
        "hands_requested_per_match": hands_requested,
        "prompt_styles": prompt_styles,
        "opponents": opponents,
        "totals": {
            "matches": len(rows),
            "hands_played": total_hands_played,
            "weighted_average_bb_per_hand": weighted_average_bb_per_hand,
            "total_live_decisions_used": sum(row["live_decisions_used"] for row in rows),
            "total_api_failures": sum(row["api_failures"] for row in rows),
            "total_input_tokens": sum(row["total_input_tokens"] for row in rows),
            "total_output_tokens": sum(row["total_output_tokens"] for row in rows),
            "total_cached_tokens": sum(row["total_cached_tokens"] for row in rows),
        },
        "prompt_style_leaderboard": prompt_style_leaderboard,
        "opponent_breakdown": opponent_breakdown,
        "best_prompt_style_by_opponent": best_prompt_style_by_opponent,
        "results": rows,
    }


def build_run_report_markdown(summary: dict) -> str:
    totals = summary["totals"]
    lines = [
        "# Grok Poker Run Report",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Mode: {'live' if summary['live_mode'] else 'dry-run'}",
        f"- Matches: {totals['matches']}",
        f"- Hands played: {totals['hands_played']}",
        f"- Weighted BB/hand: {totals['weighted_average_bb_per_hand']:+.3f}",
        f"- Live decisions used: {totals['total_live_decisions_used']}",
        f"- API failures: {totals['total_api_failures']}",
        f"- Input tokens: {totals['total_input_tokens']}",
        f"- Output tokens: {totals['total_output_tokens']}",
        f"- Cached input tokens: {totals['total_cached_tokens']}",
        "",
        "## Prompt Style Leaderboard",
        "",
        "| Prompt Style | Avg BB/Hand | Avg Fallback | Avg Parse Success | Live Decisions | API Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["prompt_style_leaderboard"]:
        lines.append(
            "| {prompt_style} | {bb:+.3f} | {fallback:.2f} | {parse:.2f} | {live} | {failures} |".format(
                prompt_style=row["prompt_style"],
                bb=row["average_bb_per_hand"],
                fallback=row["average_fallback_rate"],
                parse=row["average_parse_success_rate"],
                live=row["live_decisions_used"],
                failures=row["api_failures"],
            )
        )

    lines.extend(
        [
            "",
            "## Best Prompt Style By Opponent",
            "",
            "| Opponent | Best Prompt Style | BB/Hand | Summary |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for row in summary["best_prompt_style_by_opponent"]:
        lines.append(
            "| {opponent} | {style} | {bb:+.3f} | `{path}` |".format(
                opponent=row["opponent_kind"],
                style=row["prompt_style"],
                bb=row["hero_bb_per_hand"],
                path=row["summary_path"],
            )
        )

    lines.extend(
        [
            "",
            "## Match Results",
            "",
            "| Prompt Style | Opponent | BB/Hand | Net Chips | Fallback | Parse Success | Logs |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in summary["results"]:
        lines.append(
            "| {prompt_style} | {opponent_kind} | {hero_bb_per_hand:+.3f} | {hero_net_chips:+d} | "
            "{fallback_rate:.2f} | {parse_success_rate:.2f} | `{decision_log_path}` |".format(**row)
        )

    return "\n".join(lines) + "\n"
