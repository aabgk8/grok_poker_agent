# Portfolio Artifacts

Generated: 2026-04-01T21:17:23

This folder contains the small, GitHub-friendly subset of files that best tell the project story.
Raw JSONL decision logs remain in the run folders and are intentionally not part of the curated portfolio set.

If you are scanning the repo quickly, start with:

- `INTERVIEW_STUDY_SUMMARY.md`
- `prompt_sweep_report.md`
- `adaptive_optimizer_report.md`

## Include In GitHub

- `INTERVIEW_STUDY_SUMMARY.md`
- `prompt_sweep_report.md`
- `prompt_sweep_summary.json`
- `adaptive_optimizer_report.md`
- `adaptive_optimizer_summary.json`
- `adaptive_bandit_snapshot.json`
- `best_prompt_vs_advanced.json`
- `best_prompt_vs_intermediate.json`
- `best_prompt_vs_random.json`

## Prompt Sweep Highlights

- weighted result: `+0.741 BB/hand`
- live hands: `135`
- live decisions: `370`

- `advanced`: `baseline` at `+2.833 BB/hand`
- `intermediate`: `exploit` at `+4.733 BB/hand`
- `random`: `exploit` at `+1.133 BB/hand`

## Adaptive Optimizer Highlights

- weighted result: `+0.492 BB/hand`
- live hands: `60`

- `advanced`: `baseline__recent` (`baseline` + `recent`)
- `intermediate`: `exploit__balanced` (`exploit` + `balanced`)

Top strategy arms:

- `exploit__balanced`: `+1.500 BB` average reward over `10` selections
- `baseline__recent`: `+1.278 BB` average reward over `9` selections
- `baseline__balanced`: `+0.857 BB` average reward over `7` selections

## Notes

- These files are the strongest artifacts to reference in a portfolio or interview walkthrough.
- The run directories can still be kept locally for deeper analysis, but the curated set is enough for GitHub.
- This folder is intentionally lightweight: it preserves the strongest results without committing the full raw live logs.
