# Grok Poker Agent

This repo explores how far an LLM-driven poker agent can go with better prompting, retrieval, and lightweight adaptive control around a fixed model.

The project is built as a standalone evaluation harness for heads-up Texas Hold'em and focuses on:

- prompt engineering for poker decisions
- retrieval of relevant past hands and opponent tendencies
- structured logging of prompts, actions, token usage, and outcomes
- live evaluation of Grok-driven play against local benchmark opponents
- adaptive "RL around Grok" via prompt and memory strategy selection

It includes a compact vendored subset of the local poker engine so the experiments are reproducible without depending on another repo.

## Why It Is Interesting

- It treats the model as a policy that can be improved without fine-tuning.
- It shows that prompt framing alone can materially change decision quality.
- It adds an opponent-aware bandit layer that learns which prompt and memory strategy to use in different matchups.
- It keeps experiments cost-aware through dry-run mode, budget caps, capped output tokens, and curated artifacts.

## Current Scope

This scaffold is safe by default:

- no API calls happen unless you pass `--live`
- if live mode is off, the Grok policy uses a local fallback policy while still building prompts and logging decisions
- the repo includes a compact local `poker_agent_v2` engine subset for evaluation

That means we can develop prompts, logging, and memory logic without spending money.

## Portfolio Snapshot

The strongest live study artifacts are already distilled into a small GitHub-friendly set:

- `portfolio_artifacts/README.md`
- `portfolio_artifacts/INTERVIEW_STUDY_SUMMARY.md`
- `portfolio_artifacts/prompt_sweep_report.md`
- `portfolio_artifacts/adaptive_optimizer_report.md`

Current live-study highlights:

- prompt-style sweep over `135` hands produced `+0.741 BB/hand` overall
- `exploit` was the best overall prompt style at `+2.167 BB/hand`
- adaptive bandit optimization over prompt + memory strategy produced `+0.492 BB/hand` overall
- the bandit learned different preferences by opponent: `baseline__recent` for `advanced`, `exploit__balanced` for `intermediate`

If you only open three files, start with:

- `portfolio_artifacts/INTERVIEW_STUDY_SUMMARY.md`
- `portfolio_artifacts/prompt_sweep_report.md`
- `portfolio_artifacts/adaptive_optimizer_report.md`

## Layout

- `grok_poker_agent/config.py`: environment and runtime configuration
- `grok_poker_agent/prompts.py`: prompt templates and response parsing
- `grok_poker_agent/memory.py`: retrieval-friendly decision memory store
- `grok_poker_agent/client.py`: xAI client wrapper with safe live-mode gating
- `grok_poker_agent/policy.py`: Grok-backed poker policy with dry-run fallback
- `grok_poker_agent/strategy.py`: prompt-style and memory-mode strategy definitions
- `grok_poker_agent/bandit.py`: opponent-aware UCB bandit for strategy selection
- `grok_poker_agent/evaluation.py`: local benchmark runner against bundled heuristic opponents
- `grok_poker_agent/analysis.py`: aggregate summaries and markdown experiment reports
- `grok_poker_agent/cli.py`: command line entrypoint
- `grok_poker_agent/optimizer.py`: adaptive "RL around Grok" optimizer entrypoint
- `grok_poker_agent/portfolio.py`: export curated portfolio artifacts from larger run folders
- `poker_agent_v2/`: vendored local poker engine subset used for evaluation

## Live Mode

Live mode requires:

- `XAI_API_KEY`
- `XAI_MODEL`
- `--live`

The model name is intentionally not hard-coded in source so this project does not quietly go stale when xAI changes model naming.

You can provide these either as shell environment variables or by copying `.env.example` to `.env`.

For GitHub safety, `.env` is ignored and only `.env.example` is meant to be committed.

## Example Commands

Dry run against all three benchmark opponents:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --opponents random intermediate advanced --hands 25
```

Dry run with a different local fallback:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --opponents advanced --hands 50 --dry-run-policy heuristic_tight
```

Live xAI call path:

```powershell
$env:XAI_API_KEY="your_key"
$env:XAI_MODEL="your_model"
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --live --opponents intermediate --hands 25
```

Using a local `.env` file instead of exporting vars each session:

```powershell
Copy-Item .env.example .env
# then edit .env and fill in XAI_API_KEY / XAI_MODEL
```

Prompt-style experiment sweep:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --prompt-styles baseline exploit concise --opponents random advanced --hands 25
```

More robust live evaluation with a budget and stateful response chaining:

```powershell
$env:XAI_API_KEY="your_key"
$env:XAI_MODEL="your_model"
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --live --use-previous-response-id --max-live-decisions 100 --opponents advanced --hands 50
```

Seed live or dry-run experiments with a prior memory snapshot:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent --memory-path outputs\baseline\advanced_memory_snapshot.jsonl --opponents advanced --hands 25
```

Adaptive strategy optimization around Grok:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent.optimizer --opponents random intermediate advanced --prompt-styles baseline concise exploit --memory-modes balanced recent positive --passes 3 --hands 25
```

Export a clean GitHub-ready artifact bundle from the latest live studies:

```powershell
C:\Users\aabgk\anaconda3\envs\poker_env2\python.exe -m grok_poker_agent.portfolio
```

## Robustness Features

- live-call budget guard to prevent surprise spend
- dry-run fallback path that still builds prompts and logs everything
- opponent tendency summaries injected into each prompt
- retrieval over prior decisions and outcomes
- more forgiving response parser that can recover from loose JSON and generic action wording
- structured decision logs including parse mode, confidence, rationale, and token metadata when present
- response/session identifiers ready for conversation continuity and caching
- aggregate run summaries plus a human-readable `run_report.md` across prompt styles and opponents
- opponent-aware bandit optimization that can learn different prompt/memory preferences against different benchmark opponents
- per-hand strategy-selection logs and final bandit snapshots for offline analysis

## RL Around Grok

The new optimizer is the first pass at "RL around Grok" rather than "RL inside Grok":

- each strategy arm is a combination of prompt style and memory-selection mode
- the bandit chooses a strategy per hand, observes the hand reward in BB, and updates its preference for that opponent context
- in live mode, the selected strategy changes the actual prompt/memory fed to Grok
- in dry-run mode, the pipeline still works locally and uses style-specific fallback policies as cheap stand-ins so the optimization loop can be tested without API spend

Optimizer outputs include:

- `bandit_snapshot.json`
- `optimization_summary.json`
- `optimization_report.md`
- per-match `*_strategy_selection_logs.jsonl`

## Interview Framing

This repo is strongest as a decision-systems and experimentation project, not as a claim that the agent is "solved."

Good framing:

- I built a local evaluation harness for an LLM poker agent.
- I measured how prompt style changed performance against different opponent types.
- I added structured memory retrieval and opponent summaries to the decision context.
- I implemented an adaptive bandit that learns which prompt and memory strategy to use by opponent.
- I kept the work reproducible and cost-aware with dry-run mode, token budgets, and curated portfolio artifacts.

## GitHub Packaging

The raw live run folders are useful locally but noisy for a public repo. The intended GitHub flow is:

1. Keep raw run folders local for deep inspection.
2. Export the curated subset into `portfolio_artifacts/`.
3. Commit the curated reports, summaries, and bandit snapshot instead of the full JSONL logs.

The nested `.gitignore` is set up to ignore the large live output folders while allowing `portfolio_artifacts/`.

## Near-Term Next Steps

1. Add a small local critic that scores Grok actions from logged state/action/outcome tuples and feeds back into the bandit.
2. Add richer memory filters keyed by opponent style, showdown confidence, and action-specific regret.
3. Add resume support so the optimizer can continue from an existing `bandit_snapshot.json`.
4. Later decide whether this repo should keep depending on `poker_agent_v2` or copy the engine into a standalone shared package.
