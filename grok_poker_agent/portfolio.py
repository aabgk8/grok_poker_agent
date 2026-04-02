from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from datetime import datetime

if __package__ in (None, ""):
    sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent.parent))


def _copy_file(source: pathlib.Path, destination: pathlib.Path) -> pathlib.Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def _read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_rel_path(path_text: str) -> pathlib.Path:
    return pathlib.Path(path_text.replace("\\", "/"))


def _resolve_existing_path(path_text: str, *, repo_root: pathlib.Path) -> pathlib.Path:
    candidate = _normalize_rel_path(path_text)
    if candidate.exists():
        return candidate

    if candidate.parts and candidate.parts[0] == repo_root.name:
        trimmed = pathlib.Path(*candidate.parts[1:])
        if trimmed.exists():
            return trimmed

    resolved = repo_root / candidate
    if resolved.exists():
        return resolved

    if candidate.parts and candidate.parts[0] == repo_root.name:
        trimmed_resolved = repo_root / pathlib.Path(*candidate.parts[1:])
        if trimmed_resolved.exists():
            return trimmed_resolved

    return candidate


def _build_portfolio_readme(
    *,
    generated_at: str,
    study_summary_filename: str,
    sweep_summary: dict,
    optimizer_summary: dict,
) -> str:
    best_prompt_lines = []
    for row in sweep_summary.get("best_prompt_style_by_opponent", []):
        best_prompt_lines.append(
            f"- `{row['opponent_kind']}`: `{row['prompt_style']}` at `{row['hero_bb_per_hand']:+.3f} BB/hand`"
        )

    best_strategy_lines = []
    for row in optimizer_summary.get("best_strategy_by_opponent", []):
        best_strategy_lines.append(
            f"- `{row['opponent_kind']}`: `{row['strategy_key']}` "
            f"(`{row['prompt_style']}` + `{row['memory_selection_mode']}`)"
        )

    strategy_leaderboard_lines = []
    for row in optimizer_summary.get("strategy_leaderboard", [])[:3]:
        strategy_leaderboard_lines.append(
            f"- `{row['strategy_key']}`: `{row['average_reward_bb']:+.3f} BB` average reward "
            f"over `{row['selection_count']}` selections"
        )

    lines = [
        "# Portfolio Artifacts",
        "",
        f"Generated: {generated_at}",
        "",
        "This folder contains the small, GitHub-friendly subset of files that best tell the project story.",
        "Raw JSONL decision logs remain in the run folders and are intentionally not part of the curated portfolio set.",
        "",
        "## Include In GitHub",
        "",
        f"- `{study_summary_filename}`",
        "- `prompt_sweep_report.md`",
        "- `prompt_sweep_summary.json`",
        "- `adaptive_optimizer_report.md`",
        "- `adaptive_optimizer_summary.json`",
        "- `adaptive_bandit_snapshot.json`",
        "- `best_prompt_vs_advanced.json`",
        "- `best_prompt_vs_intermediate.json`",
        "- `best_prompt_vs_random.json`",
        "",
        "## Prompt Sweep Highlights",
        "",
        f"- weighted result: `{sweep_summary['totals']['weighted_average_bb_per_hand']:+.3f} BB/hand`",
        f"- live hands: `{sweep_summary['totals']['hands_played']}`",
        f"- live decisions: `{sweep_summary['totals']['total_live_decisions_used']}`",
        "",
        *best_prompt_lines,
        "",
        "## Adaptive Optimizer Highlights",
        "",
        f"- weighted result: `{optimizer_summary['totals']['weighted_average_bb_per_hand']:+.3f} BB/hand`",
        f"- live hands: `{optimizer_summary['totals']['hands_played']}`",
        "",
        *best_strategy_lines,
        "",
        "Top strategy arms:",
        "",
        *strategy_leaderboard_lines,
        "",
        "## Notes",
        "",
        "- These files are the strongest artifacts to reference in a portfolio or interview walkthrough.",
        "- The run directories can still be kept locally for deeper analysis, but the curated set is enough for GitHub.",
    ]
    return "\n".join(lines) + "\n"


def export_portfolio_artifacts(
    *,
    sweep_dir: pathlib.Path,
    optimizer_dir: pathlib.Path,
    destination_dir: pathlib.Path,
    study_summary_path: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    if study_summary_path is None:
        study_summary_path = destination_dir.parent / "INTERVIEW_STUDY_SUMMARY.md"
    repo_root = pathlib.Path.cwd()

    sweep_summary_path = sweep_dir / "run_summary.json"
    sweep_report_path = sweep_dir / "run_report.md"
    optimizer_summary_path = optimizer_dir / "optimization_summary.json"
    optimizer_report_path = optimizer_dir / "optimization_report.md"
    bandit_snapshot_path = optimizer_dir / "bandit_snapshot.json"

    sweep_summary = _read_json(sweep_summary_path)
    optimizer_summary = _read_json(optimizer_summary_path)

    destination_dir.mkdir(parents=True, exist_ok=True)
    copied_paths: list[pathlib.Path] = []
    copied_paths.append(_copy_file(study_summary_path, destination_dir / study_summary_path.name))
    copied_paths.append(_copy_file(sweep_summary_path, destination_dir / "prompt_sweep_summary.json"))
    copied_paths.append(_copy_file(sweep_report_path, destination_dir / "prompt_sweep_report.md"))
    copied_paths.append(_copy_file(optimizer_summary_path, destination_dir / "adaptive_optimizer_summary.json"))
    copied_paths.append(_copy_file(optimizer_report_path, destination_dir / "adaptive_optimizer_report.md"))
    copied_paths.append(_copy_file(bandit_snapshot_path, destination_dir / "adaptive_bandit_snapshot.json"))

    best_prompt_targets = {
        row["opponent_kind"]: row["summary_path"]
        for row in sweep_summary.get("best_prompt_style_by_opponent", [])
    }
    for opponent_kind, summary_path_text in sorted(best_prompt_targets.items()):
        source_path = _resolve_existing_path(summary_path_text, repo_root=repo_root)
        copied_paths.append(
            _copy_file(
                source_path,
                destination_dir / f"best_prompt_vs_{opponent_kind}.json",
            )
        )

    portfolio_readme = _build_portfolio_readme(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        study_summary_filename=study_summary_path.name,
        sweep_summary=sweep_summary,
        optimizer_summary=optimizer_summary,
    )
    readme_path = destination_dir / "README.md"
    readme_path.write_text(portfolio_readme, encoding="utf-8")
    copied_paths.append(readme_path)
    return copied_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a small portfolio-friendly subset of Grok poker study artifacts.")
    parser.add_argument("--sweep-dir", default="outputs_live_study_v1")
    parser.add_argument("--optimizer-dir", default="optimization_live_study_v1")
    parser.add_argument("--destination-dir", default="portfolio_artifacts")
    parser.add_argument("--study-summary", default="INTERVIEW_STUDY_SUMMARY.md")
    args = parser.parse_args()

    copied_paths = export_portfolio_artifacts(
        sweep_dir=pathlib.Path(args.sweep_dir),
        optimizer_dir=pathlib.Path(args.optimizer_dir),
        destination_dir=pathlib.Path(args.destination_dir),
        study_summary_path=pathlib.Path(args.study_summary),
    )
    for path in copied_paths:
        print(path)


if __name__ == "__main__":
    main()
