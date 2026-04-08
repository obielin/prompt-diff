"""
prompt-diff
===========
Diff two LLM prompts at text, semantic, and behavioural levels.
Catch regressions before they ship.

Quick start:
    from prompt_diff import PromptDiffer

    differ = PromptDiffer()

    result = differ.diff(
        prompt_a="You are a helpful assistant. Answer concisely.",
        prompt_b="You are an expert analyst. Provide detailed responses with citations.",
    )

    print(result.change_type)         # ChangeType.SIGNIFICANT
    print(result.summary)             # human-readable summary
    print(result.exit_code)           # 2 — use in CI pipelines
    print(result.requires_review)     # True

    # Text diff (like git diff)
    print(differ.text_diff(prompt_a, prompt_b))

    # Behaviour changes
    for bc in result.behaviour_changes:
        print(f"{bc.dimension.value}: {bc.description}")
"""

from prompt_diff.differ import PromptDiffer
from prompt_diff.models import (
    BehaviourChange,
    BehaviourDimension,
    ChangeType,
    DiffResult,
    TextChange,
)
from prompt_diff.text_diff import unified_diff

__version__ = "1.0.0"
__author__ = "Linda Oraegbunam"
__all__ = [
    "PromptDiffer",
    "DiffResult",
    "TextChange",
    "BehaviourChange",
    "BehaviourDimension",
    "ChangeType",
    "unified_diff",
]
