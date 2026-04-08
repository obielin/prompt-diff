"""
Core data models for prompt-diff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChangeType(str, Enum):
    """How much a prompt changed."""

    IDENTICAL = "identical"  # No change at all
    COSMETIC = "cosmetic"  # Whitespace/formatting only — no semantic impact
    MINOR = "minor"  # Small wording changes — likely no behaviour change
    MODERATE = "moderate"  # Meaningful changes — may affect outputs
    SIGNIFICANT = "significant"  # Major changes — will likely change behaviour
    BREAKING = "breaking"  # Complete rewrite or fundamental constraint change


class BehaviourDimension(str, Enum):
    """Dimensions of LLM behaviour that a prompt controls."""

    TONE = "tone"  # Formal/informal, friendly/authoritative
    PERSONA = "persona"  # Role the LLM is playing
    TASK = "task"  # What the LLM is asked to do
    CONSTRAINTS = "constraints"  # What the LLM must/must not do
    OUTPUT_FORMAT = "output_format"  # How the output should be structured
    SAFETY_GUARDRAILS = "safety_guardrails"  # Safety and refusal behaviours
    CONTEXT = "context"  # Background context provided
    EXAMPLES = "examples"  # Few-shot examples


@dataclass
class TextChange:
    """A single line-level change between two prompts."""

    line_number_old: int | None
    line_number_new: int | None
    old_text: str
    new_text: str
    change_type: str  # 'added', 'removed', 'modified'

    def __repr__(self) -> str:
        return f"TextChange({self.change_type}: {self.old_text[:40]!r} → {self.new_text[:40]!r})"


@dataclass
class BehaviourChange:
    """A change detected in a specific behaviour dimension."""

    dimension: BehaviourDimension
    description: str  # What changed
    old_value: str  # Old behaviour description
    new_value: str  # New behaviour description
    impact: str  # Expected impact on outputs
    severity: ChangeType = ChangeType.MODERATE

    def __repr__(self) -> str:
        return f"BehaviourChange({self.dimension.value}: {self.description[:60]})"


@dataclass
class DiffResult:
    """
    Complete diff result between two prompts.

    Attributes:
        prompt_a:          Original prompt text
        prompt_b:          New prompt text
        change_type:       Overall severity of change
        text_changes:      Line-level text differences
        behaviour_changes: Changes to specific behaviour dimensions
        summary:           Human-readable summary of what changed
        recommendation:    Suggested action (e.g. 'review', 'test', 'approve')
        tokens_added:      Approximate tokens added
        tokens_removed:    Approximate tokens removed
        similarity_score:  0.0–1.0 text similarity (1.0 = identical)
        analysis_used_llm: Whether LLM was used for behavioural analysis
    """

    prompt_a: str
    prompt_b: str
    change_type: ChangeType
    text_changes: list[TextChange] = field(default_factory=list)
    behaviour_changes: list[BehaviourChange] = field(default_factory=list)
    summary: str = ""
    recommendation: str = ""
    tokens_added: int = 0
    tokens_removed: int = 0
    similarity_score: float = 1.0
    analysis_used_llm: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_changes(self) -> bool:
        return self.change_type != ChangeType.IDENTICAL

    @property
    def is_safe_to_deploy(self) -> bool:
        """True if changes are minor enough to not require review."""
        return self.change_type in (ChangeType.IDENTICAL, ChangeType.COSMETIC)

    @property
    def requires_review(self) -> bool:
        """True if changes should be reviewed before deploying."""
        return self.change_type in (
            ChangeType.MODERATE,
            ChangeType.SIGNIFICANT,
            ChangeType.BREAKING,
        )

    @property
    def exit_code(self) -> int:
        """
        Exit code suitable for CI pipelines.
        0 = safe (identical or cosmetic)
        1 = minor changes (review recommended)
        2 = significant changes (review required)
        3 = breaking changes (block deploy)
        """
        codes = {
            ChangeType.IDENTICAL: 0,
            ChangeType.COSMETIC: 0,
            ChangeType.MINOR: 1,
            ChangeType.MODERATE: 1,
            ChangeType.SIGNIFICANT: 2,
            ChangeType.BREAKING: 3,
        }
        return codes.get(self.change_type, 1)

    @property
    def affected_dimensions(self) -> list[BehaviourDimension]:
        """List of behaviour dimensions that changed."""
        return [bc.dimension for bc in self.behaviour_changes]

    def __repr__(self) -> str:
        return (
            f"DiffResult({self.change_type.value}, "
            f"similarity={self.similarity_score:.2f}, "
            f"behaviour_changes={len(self.behaviour_changes)}, "
            f"exit_code={self.exit_code})"
        )
