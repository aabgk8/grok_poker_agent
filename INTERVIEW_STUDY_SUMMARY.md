# Grok Poker Agent Study Summary

This repo is best presented as a cost-aware LLM decision-systems project: a live-evaluated poker agent that combines prompting, retrieval, structured logging, and adaptive strategy selection around a fixed model.

## Scope

This study used the local heads-up Texas Hold'em engine in `poker_agent_v2` and live xAI API calls in `grok_poker_agent` to evaluate:

- prompt-style effects on poker decision quality
- token usage and parse reliability in live Grok play
- an adaptive "RL around Grok" bandit that selects prompt and memory strategies per hand

All live runs used `grok-4-fast-non-reasoning` with capped output tokens to keep cost low while still generating real API-driven decisions.

## Study 1: Prompt-Style Sweep

Artifacts:

- `outputs_live_study_v1/run_summary.json`
- `outputs_live_study_v1/run_report.md`

Configuration:

- prompt styles: `baseline`, `concise`, `exploit`
- opponents: `random`, `intermediate`, `advanced`
- hands: `15` per matchup
- total live hands: `135`

Top findings:

- overall weighted result: `+0.741 BB/hand`
- total live decisions: `370`
- API failures: `0`
- parse success rate: `100%` across all 9 live matchups
- best overall prompt style: `exploit` at `+2.167 BB/hand`

Best prompt style by opponent:

- `random`: `exploit` at `+1.133 BB/hand`
- `intermediate`: `exploit` at `+4.733 BB/hand`
- `advanced`: `baseline` at `+2.833 BB/hand`

Interpretation:

- more exploitative prompting helped most against weaker and mid-strength opponents
- the stronger opponent responded better to a more disciplined baseline prompt
- prompt framing alone changed performance materially even with the same underlying model

## Study 2: Adaptive Bandit Over Prompt + Memory Strategy

Artifacts:

- `optimization_live_study_v1/optimization_summary.json`
- `optimization_live_study_v1/optimization_report.md`
- `optimization_live_study_v1/bandit_snapshot.json`

Configuration:

- prompt styles: `baseline`, `concise`, `exploit`
- memory modes: `balanced`, `recent`, `positive`
- opponents: `intermediate`, `advanced`
- passes: `2`
- hands per match: `15`
- total live hands: `60`

Top findings:

- overall weighted result: `+0.492 BB/hand`
- total live decisions: `146`
- API failures: `0`

Best learned strategy by opponent:

- `advanced`: `baseline__recent`
- `intermediate`: `exploit__balanced`

Top strategy leaderboard:

- `exploit__balanced`: `+1.500 BB` average reward
- `baseline__recent`: `+1.278 BB` average reward
- `baseline__balanced`: `+0.857 BB` average reward

Interpretation:

- the adaptive layer learned different strategies for different opponent types
- against `intermediate`, aggressive exploit-style prompting with balanced memory retrieval performed best
- against `advanced`, a more disciplined baseline prompt with recency-weighted memory was favored

## Cost Notes

xAI's official models page currently lists `grok-4-fast-non-reasoning` at `$0.20` input / `$0.50` output per 1M tokens.

Source:

- https://docs.x.ai/developers/models

Approximate upper-bound cost for these two main study packs:

- prompt-style sweep:
  - input tokens: `235,344`
  - output tokens: `18,594`
  - rough upper bound: about `$0.056`
- adaptive optimizer:
  - input tokens: `95,173`
  - output tokens: `7,760`
  - rough upper bound: about `$0.023`

Combined rough upper bound:

- about `$0.079`

This is an upper bound because cached input tokens were present in both runs and may reduce actual billed cost.

## Interview Framing

This project is strongest if framed as a systems-and-experimentation project rather than "I built a perfect poker bot."

Good framing:

- I built a local poker simulation environment and evaluation harness for LLM agents.
- I designed structured logging for decisions, token usage, opponent tendencies, and hand outcomes.
- I benchmarked multiple prompt policies live against heuristic opponents and found prompt framing materially changed performance.
- I implemented an opponent-aware bandit that learns which prompt and memory strategy to apply per hand.
- I kept experiments cost-aware by using token budgets, cheaper models, parse checks, and reproducible artifacts.

Avoid framing it as:

- I built a solved poker bot.
- I trained Grok directly with reinforcement learning.

## Best Files To Show

- `INTERVIEW_STUDY_SUMMARY.md`
- `portfolio_artifacts/prompt_sweep_report.md`
- `portfolio_artifacts/adaptive_optimizer_report.md`
- `portfolio_artifacts/adaptive_bandit_snapshot.json`
- `grok_poker_agent/policy.py`
- `grok_poker_agent/optimizer.py`
