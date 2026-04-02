import json
import unittest
from pathlib import Path

from poker_agent_v2.enums import Action, Street
from poker_agent_v2.models import ActionDetail, DecisionState, HandResult, PlayerView
from poker_agent_v2.simulation_runner import MatchResult

from grok_poker_agent.analysis import build_run_report_markdown, build_run_summary
from grok_poker_agent.bandit import OpponentAwareUCBStrategyBandit
from grok_poker_agent.config import XAIConfig
from grok_poker_agent.evaluation import GrokMatchArtifacts
from grok_poker_agent.memory import MemoryBank
from grok_poker_agent.opponent_tracking import OpponentSummary
from grok_poker_agent.portfolio import export_portfolio_artifacts
from grok_poker_agent.policy import AdaptiveGrokPolicy, GrokPolicy
from grok_poker_agent.prompts import build_prompt_messages, parse_action_response, parse_action_response_details
from grok_poker_agent.strategy import build_strategy_catalog
from grok_poker_agent.types import MemoryExample


def _sample_state() -> DecisionState:
    legal_actions = {
        Action.FOLD: ActionDetail(action=Action.FOLD, amount=0),
        Action.CHECK_CALL: ActionDetail(action=Action.CHECK_CALL, amount=2),
        Action.RAISE_HALF_POT: ActionDetail(action=Action.RAISE_HALF_POT, amount=8, raise_size=6),
    }
    players = (
        PlayerView(
            seat=0,
            name="Hero",
            chips=98,
            position="SB",
            street_bet=1,
            hand_bet=1,
            folded=False,
            all_in=False,
        ),
        PlayerView(
            seat=1,
            name="Opponent",
            chips=96,
            position="BB",
            street_bet=2,
            hand_bet=2,
            folded=False,
            all_in=False,
        ),
    )
    return DecisionState(
        hand_number=3,
        acting_seat=0,
        street=Street.FLOP,
        pot=6,
        amount_to_call=2,
        hole_cards=("AH", "QH"),
        community_cards=("TH", "7C", "2H"),
        legal_actions=legal_actions,
        players=players,
        history=("Seat 0 posts small blind 1", "Seat 1 posts big blind 2"),
    )


class GrokScaffoldTests(unittest.TestCase):
    def test_memory_retrieval_prefers_same_street_and_call_bucket(self) -> None:
        bank = MemoryBank(
            examples=[
                MemoryExample(
                    memory_id="best",
                    street="flop",
                    pot_bucket="small",
                    call_bucket="tiny",
                    board_size=3,
                    chosen_action="check_call",
                    outcome_bb=2.0,
                    summary="Good flop continue.",
                    tags=("suited",),
                ),
                MemoryExample(
                    memory_id="worse",
                    street="turn",
                    pot_bucket="large",
                    call_bucket="medium",
                    board_size=4,
                    chosen_action="fold",
                    outcome_bb=-1.0,
                    summary="Bad turn fold.",
                    tags=(),
                ),
            ]
        )

        retrieved = bank.retrieve(_sample_state(), limit=1)
        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0].memory_id, "best")

    def test_memory_retrieval_modes_can_prefer_recent_or_negative_examples(self) -> None:
        bank = MemoryBank(
            examples=[
                MemoryExample(
                    memory_id="older_positive",
                    street="flop",
                    pot_bucket="small",
                    call_bucket="tiny",
                    board_size=3,
                    chosen_action="check_call",
                    outcome_bb=3.0,
                    summary="Older win.",
                ),
                MemoryExample(
                    memory_id="recent_negative",
                    street="flop",
                    pot_bucket="small",
                    call_bucket="tiny",
                    board_size=3,
                    chosen_action="fold",
                    outcome_bb=-4.0,
                    summary="Recent mistake.",
                ),
            ]
        )

        state = _sample_state()
        recent = bank.retrieve(state, limit=1, selection_mode="recent")
        mistakes = bank.retrieve(state, limit=1, selection_mode="mistake_avoidance")

        self.assertEqual(recent[0].memory_id, "recent_negative")
        self.assertEqual(mistakes[0].memory_id, "recent_negative")

    def test_prompt_builder_and_action_parser(self) -> None:
        state = _sample_state()
        messages = build_prompt_messages(
            state,
            opponent_name="Advanced Opponent",
            prompt_style="baseline",
            retrieved_memories=[],
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Legal actions", messages[1]["content"])
        parsed = parse_action_response(
            '{"action":"check_call","confidence":0.72,"rationale":"draw and price"}',
            tuple(state.legal_actions.keys()),
        )
        self.assertEqual(parsed, Action.CHECK_CALL)

    def test_config_can_load_project_env_file(self) -> None:
        env_path = Path("tests") / "tmp_test.env"
        try:
            env_path.write_text(
                "XAI_API_KEY=test-key\nXAI_MODEL=test-model\nXAI_BASE_URL=https://api.x.ai/v1\n",
                encoding="utf-8",
            )
            config = XAIConfig.from_env(live_mode=True, env_file=str(env_path))
        finally:
            if env_path.exists():
                env_path.unlink()

        self.assertEqual(config.api_key, "test-key")
        self.assertEqual(config.model, "test-model")
        self.assertEqual(config.base_url, "https://api.x.ai/v1")

    def test_prompt_parser_extracts_metadata_and_handles_generic_raise(self) -> None:
        state = _sample_state()
        parsed = parse_action_response_details(
            'Decision:\n{"action":"raise","confidence":"63","rationale":"Apply pressure with equity."}',
            tuple(state.legal_actions.keys()),
        )

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.action, Action.RAISE_HALF_POT)
        self.assertAlmostEqual(parsed.confidence, 0.63)
        self.assertEqual(parsed.parse_mode, "json_generic_raise")
        self.assertEqual(parsed.rationale, "Apply pressure with equity.")

    def test_grok_policy_dry_run_logs_and_learns_memory(self) -> None:
        state = _sample_state()
        config = XAIConfig.from_env(live_mode=False, max_memories=2)
        policy = GrokPolicy(
            name="Grok Hero",
            config=config,
            opponent_name="Intermediate Opponent",
            dry_run_policy_kind="heuristic",
            big_blind=2,
        )

        action = policy.select_action(state)
        self.assertIn(action, state.legal_actions)
        self.assertEqual(len(policy.decision_logs), 1)
        self.assertTrue(policy.decision_logs[0].used_fallback)

        result = HandResult(
            hand_number=3,
            street=Street.FLOP,
            winner_seats=(0,),
            pot=10,
            starting_stacks={0: 100, 1: 100},
            net_changes={0: 6, 1: -6},
            final_stacks={0: 106, 1: 94},
            hole_cards={0: ("AH", "QH"), 1: ("KS", "KD")},
            community_cards=("TH", "7C", "2H"),
            history=("sample",),
        )
        policy.on_hand_end(result, seat=0)

        self.assertAlmostEqual(policy.decision_logs[0].final_outcome_bb, 3.0)
        self.assertEqual(len(policy.memory_bank.examples), 1)

    def test_run_summary_and_markdown_report(self) -> None:
        match_result_a = MatchResult(
            hands_played=5,
            hero_final_stack=210,
            opponent_final_stack=190,
            hero_net_chips=10,
            hero_bb_per_hand=1.0,
            hand_results=(),
        )
        match_result_b = MatchResult(
            hands_played=5,
            hero_final_stack=196,
            opponent_final_stack=204,
            hero_net_chips=-4,
            hero_bb_per_hand=-0.4,
            hand_results=(),
        )
        opponent_summary = OpponentSummary(
            opponent_name="Advanced",
            total_decisions=12,
            fold_rate=0.2,
            call_rate=0.5,
            raise_rate=0.3,
            preflop_raise_rate=0.4,
            postflop_raise_rate=0.2,
            showdowns_seen=2,
        )
        artifacts = [
            GrokMatchArtifacts(
                opponent_kind="random",
                prompt_style="baseline",
                match_result=match_result_a,
                decision_log_path="baseline/random_logs.jsonl",
                memory_snapshot_path="baseline/random_memory.jsonl",
                summary_path="baseline/random_summary.json",
                decision_count=8,
                fallback_rate=1.0,
                parse_success_rate=0.0,
                live_decisions_used=0,
                api_failures=0,
                average_confidence=None,
                average_input_tokens=0.0,
                average_output_tokens=0.0,
                average_cached_tokens=0.0,
                total_input_tokens=0,
                total_output_tokens=0,
                total_cached_tokens=0,
                fallback_reason_counts={"dry_run": 8},
                opponent_summary=opponent_summary,
            ),
            GrokMatchArtifacts(
                opponent_kind="advanced",
                prompt_style="exploit",
                match_result=match_result_b,
                decision_log_path="exploit/advanced_logs.jsonl",
                memory_snapshot_path="exploit/advanced_memory.jsonl",
                summary_path="exploit/advanced_summary.json",
                decision_count=9,
                fallback_rate=0.2,
                parse_success_rate=0.8,
                live_decisions_used=9,
                api_failures=1,
                average_confidence=0.72,
                average_input_tokens=140.0,
                average_output_tokens=24.0,
                average_cached_tokens=10.0,
                total_input_tokens=1260,
                total_output_tokens=216,
                total_cached_tokens=90,
                fallback_reason_counts={"none": 7, "api_error": 1, "parse_failure": 1},
                opponent_summary=opponent_summary,
            ),
        ]

        summary = build_run_summary(
            artifacts,
            live_mode=False,
            hands_requested=5,
            prompt_styles=["baseline", "exploit"],
            opponents=["random", "advanced"],
        )
        report = build_run_report_markdown(summary)

        self.assertEqual(summary["prompt_style_leaderboard"][0]["prompt_style"], "baseline")
        self.assertEqual(len(summary["best_prompt_style_by_opponent"]), 2)
        self.assertIn("# Grok Poker Run Report", report)
        self.assertIn("baseline", report)
        self.assertIn("exploit", report)

    def test_portfolio_export_creates_curated_bundle(self) -> None:
        base_dir = Path("tests") / "tmp_portfolio_case"
        sweep_dir = base_dir / "outputs_live_study_v1"
        optimizer_dir = base_dir / "optimization_live_study_v1"
        destination_dir = base_dir / "portfolio_artifacts"
        study_summary_path = base_dir / "INTERVIEW_STUDY_SUMMARY.md"

        try:
            (sweep_dir / "baseline").mkdir(parents=True, exist_ok=True)
            (sweep_dir / "exploit").mkdir(parents=True, exist_ok=True)
            optimizer_dir.mkdir(parents=True, exist_ok=True)
            study_summary_path.write_text("# Study\n", encoding="utf-8")

            (sweep_dir / "run_report.md").write_text("# Sweep Report\n", encoding="utf-8")
            (optimizer_dir / "optimization_report.md").write_text("# Optimizer Report\n", encoding="utf-8")
            (optimizer_dir / "bandit_snapshot.json").write_text('{"contexts":{}}', encoding="utf-8")
            (sweep_dir / "baseline" / "advanced_summary.json").write_text('{"hero_bb_per_hand":2.8}', encoding="utf-8")
            (sweep_dir / "exploit" / "random_summary.json").write_text('{"hero_bb_per_hand":1.1}', encoding="utf-8")
            (optimizer_dir / "optimization_summary.json").write_text(
                json.dumps(
                    {
                        "totals": {"weighted_average_bb_per_hand": 0.5, "hands_played": 60},
                        "best_strategy_by_opponent": [
                            {
                                "opponent_kind": "advanced",
                                "strategy_key": "baseline__recent",
                                "prompt_style": "baseline",
                                "memory_selection_mode": "recent",
                            }
                        ],
                        "strategy_leaderboard": [
                            {
                                "strategy_key": "baseline__recent",
                                "average_reward_bb": 1.2,
                                "selection_count": 5,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (sweep_dir / "run_summary.json").write_text(
                json.dumps(
                    {
                        "totals": {
                            "weighted_average_bb_per_hand": 0.7,
                            "hands_played": 135,
                            "total_live_decisions_used": 370,
                        },
                        "best_prompt_style_by_opponent": [
                            {
                                "opponent_kind": "advanced",
                                "prompt_style": "baseline",
                                "hero_bb_per_hand": 2.8,
                                "summary_path": str(sweep_dir / "baseline" / "advanced_summary.json"),
                            },
                            {
                                "opponent_kind": "random",
                                "prompt_style": "exploit",
                                "hero_bb_per_hand": 1.1,
                                "summary_path": str(sweep_dir / "exploit" / "random_summary.json"),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            exported = export_portfolio_artifacts(
                sweep_dir=sweep_dir,
                optimizer_dir=optimizer_dir,
                destination_dir=destination_dir,
                study_summary_path=study_summary_path,
            )

            self.assertTrue(any(path.name == "README.md" for path in exported))
            self.assertTrue((destination_dir / "INTERVIEW_STUDY_SUMMARY.md").exists())
            self.assertTrue((destination_dir / "prompt_sweep_report.md").exists())
            self.assertTrue((destination_dir / "adaptive_optimizer_report.md").exists())
            self.assertTrue((destination_dir / "best_prompt_vs_advanced.json").exists())
        finally:
            if base_dir.exists():
                import shutil

                shutil.rmtree(base_dir)

    def test_bandit_prefers_higher_reward_strategy_after_exploration(self) -> None:
        strategies = build_strategy_catalog(
            prompt_styles=["baseline", "exploit"],
            memory_modes=["balanced"],
            max_memories=4,
        )
        bandit = OpponentAwareUCBStrategyBandit(strategies, exploration_c=0.2, reward_clip_bb=10.0)

        first = bandit.choose_strategy("advanced")
        bandit.update("advanced", first.key, 4.0 if first.prompt_style == "baseline" else -2.0)
        second = bandit.choose_strategy("advanced")
        bandit.update("advanced", second.key, 4.0 if second.prompt_style == "baseline" else -2.0)
        third = bandit.choose_strategy("advanced")

        self.assertEqual(third.prompt_style, "baseline")

    def test_adaptive_policy_updates_bandit_and_strategy_logs(self) -> None:
        strategies = build_strategy_catalog(
            prompt_styles=["baseline", "concise"],
            memory_modes=["balanced", "recent"],
            max_memories=2,
        )
        bandit = OpponentAwareUCBStrategyBandit(strategies, exploration_c=0.3, reward_clip_bb=10.0)
        policy = AdaptiveGrokPolicy(
            name="Adaptive Hero",
            config=XAIConfig.from_env(live_mode=False, max_memories=2),
            opponent_name="Advanced Opponent",
            opponent_kind="advanced",
            strategy_catalog=strategies,
            bandit=bandit,
            big_blind=2,
            seed=11,
        )

        state = _sample_state()
        action = policy.select_action(state)
        self.assertIn(action, state.legal_actions)
        self.assertEqual(len(policy.strategy_selection_logs), 1)
        self.assertIsNotNone(policy.decision_logs[0].strategy_key)

        result = HandResult(
            hand_number=3,
            street=Street.FLOP,
            winner_seats=(0,),
            pot=10,
            starting_stacks={0: 100, 1: 100},
            net_changes={0: 6, 1: -6},
            final_stacks={0: 106, 1: 94},
            hole_cards={0: ("AH", "QH"), 1: ("KS", "KD")},
            community_cards=("TH", "7C", "2H"),
            history=("sample",),
        )
        policy.on_hand_end(result, seat=0)

        chosen_key = policy.strategy_selection_logs[0].strategy_key
        stats = bandit.get_stats("advanced", chosen_key)
        self.assertEqual(stats.selection_count, 1)
        self.assertAlmostEqual(stats.average_reward, 3.0)
        self.assertAlmostEqual(policy.strategy_selection_logs[0].reward_bb, 3.0)
        self.assertEqual(policy.strategy_selection_logs[0].selection_count_after, 1)


if __name__ == "__main__":
    unittest.main()
