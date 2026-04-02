# Grok Strategy Optimization Report

- Generated: 2026-04-01T20:49:44
- Mode: live
- Passes: 2
- Matches: 4
- Hands played: 60
- Weighted BB/hand: +0.492

## Strategy Leaderboard

| Strategy | Prompt | Memory Mode | Fallback | Selections | Avg Reward BB |
| --- | --- | --- | --- | ---: | ---: |
| exploit__balanced | exploit | balanced | heuristic_aggressive | 10 | +1.500 |
| baseline__recent | baseline | recent | heuristic | 9 | +1.278 |
| baseline__balanced | baseline | balanced | heuristic | 7 | +0.857 |
| concise__recent | concise | recent | heuristic_tight | 9 | +0.778 |
| concise__balanced | concise | balanced | heuristic_tight | 5 | +0.600 |
| exploit__recent | exploit | recent | heuristic_aggressive | 4 | +0.375 |
| exploit__positive | exploit | positive | heuristic_aggressive | 11 | -0.182 |
| baseline__positive | baseline | positive | heuristic | 3 | -1.833 |
| concise__positive | concise | positive | heuristic_tight | 2 | -4.500 |

## Best Strategy By Opponent

| Opponent | Strategy | Prompt | Memory Mode | Fallback |
| --- | --- | --- | --- | --- |
| advanced | baseline__recent | baseline | recent | heuristic |
| intermediate | exploit__balanced | exploit | balanced | heuristic_aggressive |

## Match Results

| Pass | Opponent | BB/Hand | Net Chips | Strategies Used | Summary |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | intermediate | +0.200 | +6 | baseline__balanced:3, baseline__positive:1, baseline__recent:1, concise__balanced:1, concise__positive:1, concise__recent:1, exploit__balanced:3, exploit__positive:3, exploit__recent:1 | `grok_poker_agent\optimization_live_study_v1\pass_01\intermediate_summary.json` |
| 1 | advanced | +4.000 | +120 | baseline__balanced:2, baseline__positive:1, baseline__recent:3, concise__balanced:2, concise__positive:1, concise__recent:3, exploit__balanced:1, exploit__positive:1, exploit__recent:1 | `grok_poker_agent\optimization_live_study_v1\pass_01\advanced_summary.json` |
| 2 | intermediate | +0.233 | +7 | baseline__positive:1, concise__recent:1, exploit__balanced:6, exploit__positive:7 | `grok_poker_agent\optimization_live_study_v1\pass_02\intermediate_summary.json` |
| 2 | advanced | -2.467 | -74 | baseline__balanced:2, baseline__recent:5, concise__balanced:2, concise__recent:4, exploit__recent:2 | `grok_poker_agent\optimization_live_study_v1\pass_02\advanced_summary.json` |
