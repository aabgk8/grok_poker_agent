# Grok Poker Run Report

- Generated: 2026-04-01T20:46:39
- Mode: live
- Matches: 9
- Hands played: 135
- Weighted BB/hand: +0.741
- Live decisions used: 370
- API failures: 0
- Input tokens: 235344
- Output tokens: 18594
- Cached input tokens: 73741

## Prompt Style Leaderboard

| Prompt Style | Avg BB/Hand | Avg Fallback | Avg Parse Success | Live Decisions | API Failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| exploit | +2.167 | 0.00 | 1.00 | 117 | 0 |
| baseline | +0.378 | 0.00 | 1.00 | 131 | 0 |
| concise | -0.322 | 0.00 | 1.00 | 122 | 0 |

## Best Prompt Style By Opponent

| Opponent | Best Prompt Style | BB/Hand | Summary |
| --- | --- | ---: | --- |
| advanced | baseline | +2.833 | `grok_poker_agent\outputs_live_study_v1\baseline\advanced_summary.json` |
| intermediate | exploit | +4.733 | `grok_poker_agent\outputs_live_study_v1\exploit\intermediate_summary.json` |
| random | exploit | +1.133 | `grok_poker_agent\outputs_live_study_v1\exploit\random_summary.json` |

## Match Results

| Prompt Style | Opponent | BB/Hand | Net Chips | Fallback | Parse Success | Logs |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline | random | -1.133 | -34 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\baseline\random_decision_logs.jsonl` |
| baseline | intermediate | -0.567 | -17 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\baseline\intermediate_decision_logs.jsonl` |
| baseline | advanced | +2.833 | +85 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\baseline\advanced_decision_logs.jsonl` |
| concise | random | -0.167 | -5 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\concise\random_decision_logs.jsonl` |
| concise | intermediate | +0.133 | +4 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\concise\intermediate_decision_logs.jsonl` |
| concise | advanced | -0.933 | -28 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\concise\advanced_decision_logs.jsonl` |
| exploit | random | +1.133 | +34 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\exploit\random_decision_logs.jsonl` |
| exploit | intermediate | +4.733 | +142 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\exploit\intermediate_decision_logs.jsonl` |
| exploit | advanced | +0.633 | +19 | 0.00 | 1.00 | `grok_poker_agent\outputs_live_study_v1\exploit\advanced_decision_logs.jsonl` |
