from __future__ import annotations

from dataclasses import asdict, dataclass


MEMORY_SELECTION_MODES = (
    "balanced",
    "recent",
    "positive",
    "mistake_avoidance",
)

DEFAULT_DRY_RUN_POLICY_BY_STYLE = {
    "baseline": "heuristic",
    "concise": "heuristic_tight",
    "exploit": "heuristic_aggressive",
}


@dataclass(frozen=True)
class PromptStrategySpec:
    key: str
    prompt_style: str
    memory_selection_mode: str = "balanced"
    max_memories: int | None = None
    fallback_policy_kind: str = "heuristic"

    def to_dict(self) -> dict:
        return asdict(self)


def build_strategy_catalog(
    *,
    prompt_styles: list[str],
    memory_modes: list[str],
    max_memories: int,
    default_fallback_policy: str = "heuristic",
) -> list[PromptStrategySpec]:
    catalog: list[PromptStrategySpec] = []
    seen_keys: set[str] = set()
    unique_prompt_styles = list(dict.fromkeys(prompt_styles))
    unique_memory_modes = list(dict.fromkeys(memory_modes))

    for memory_mode in unique_memory_modes:
        if memory_mode not in MEMORY_SELECTION_MODES:
            raise ValueError(
                f"Unknown memory selection mode: {memory_mode}. "
                f"Choose from: {', '.join(MEMORY_SELECTION_MODES)}."
            )

    for prompt_style in unique_prompt_styles:
        fallback_kind = DEFAULT_DRY_RUN_POLICY_BY_STYLE.get(prompt_style, default_fallback_policy)
        for memory_mode in unique_memory_modes:
            key = f"{prompt_style}__{memory_mode}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            catalog.append(
                PromptStrategySpec(
                    key=key,
                    prompt_style=prompt_style,
                    memory_selection_mode=memory_mode,
                    max_memories=max_memories,
                    fallback_policy_kind=fallback_kind,
                )
            )
    return catalog
