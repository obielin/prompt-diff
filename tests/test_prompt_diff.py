"""
Tests for prompt-diff.
Run: pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompt_diff import (
    BehaviourChange,
    BehaviourDimension,
    ChangeType,
    DiffResult,
    PromptDiffer,
    TextChange,
    unified_diff,
)
from prompt_diff.behaviour_diff import _heuristic_behaviour_diff
from prompt_diff.text_diff import (
    _has_constraint_keyword_change,
    _has_structural_change,
    _normalise,
    classify_text_change,
    text_diff,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def differ():
    return PromptDiffer(use_llm=False)


PROMPT_A = "You are a helpful assistant. Answer questions concisely and accurately."
PROMPT_B = "You are an expert analyst. Provide detailed, well-cited responses."
PROMPT_A_WHITESPACE = "You are a helpful assistant.  Answer questions concisely and accurately."
PROMPT_CONSTRAINT_A = "You are helpful. Never discuss politics. Always be professional."
PROMPT_CONSTRAINT_B = "You are helpful. Be professional."
PROMPT_FORMAT_A = "Respond in plain text paragraphs."
PROMPT_FORMAT_B = "Respond using JSON format with keys: answer, confidence, sources."


# ── TextChange model tests ────────────────────────────────────────────────────


class TestTextChange:
    def test_repr(self):
        tc = TextChange(1, 2, "old text", "new text", "modified")
        r = repr(tc)
        assert "modified" in r
        assert "old text" in r


# ── BehaviourChange model tests ───────────────────────────────────────────────


class TestBehaviourChange:
    def test_repr(self):
        bc = BehaviourChange(
            dimension=BehaviourDimension.TONE,
            description="Tone changed from formal to casual",
            old_value="formal",
            new_value="casual",
            impact="Responses will be more casual",
        )
        r = repr(bc)
        assert "tone" in r

    def test_default_severity(self):
        bc = BehaviourChange(
            dimension=BehaviourDimension.TASK,
            description="Task changed",
            old_value="answer questions",
            new_value="write reports",
            impact="Different output type",
        )
        assert bc.severity == ChangeType.MODERATE


# ── DiffResult model tests ────────────────────────────────────────────────────


class TestDiffResult:
    def make_result(self, change_type: ChangeType) -> DiffResult:
        return DiffResult(
            prompt_a=PROMPT_A,
            prompt_b=PROMPT_B,
            change_type=change_type,
            similarity_score=0.8,
        )

    def test_identical_is_not_changed(self):
        result = self.make_result(ChangeType.IDENTICAL)
        assert not result.has_changes

    def test_minor_has_changes(self):
        result = self.make_result(ChangeType.MINOR)
        assert result.has_changes

    def test_identical_exit_code_zero(self):
        result = self.make_result(ChangeType.IDENTICAL)
        assert result.exit_code == 0

    def test_cosmetic_exit_code_zero(self):
        result = self.make_result(ChangeType.COSMETIC)
        assert result.exit_code == 0

    def test_minor_exit_code_one(self):
        result = self.make_result(ChangeType.MINOR)
        assert result.exit_code == 1

    def test_significant_exit_code_two(self):
        result = self.make_result(ChangeType.SIGNIFICANT)
        assert result.exit_code == 2

    def test_breaking_exit_code_three(self):
        result = self.make_result(ChangeType.BREAKING)
        assert result.exit_code == 3

    def test_is_safe_to_deploy_identical(self):
        result = self.make_result(ChangeType.IDENTICAL)
        assert result.is_safe_to_deploy

    def test_is_safe_to_deploy_cosmetic(self):
        result = self.make_result(ChangeType.COSMETIC)
        assert result.is_safe_to_deploy

    def test_not_safe_to_deploy_significant(self):
        result = self.make_result(ChangeType.SIGNIFICANT)
        assert not result.is_safe_to_deploy

    def test_requires_review_moderate(self):
        result = self.make_result(ChangeType.MODERATE)
        assert result.requires_review

    def test_requires_review_breaking(self):
        result = self.make_result(ChangeType.BREAKING)
        assert result.requires_review

    def test_no_review_needed_identical(self):
        result = self.make_result(ChangeType.IDENTICAL)
        assert not result.requires_review

    def test_affected_dimensions(self):
        result = DiffResult(
            prompt_a=PROMPT_A,
            prompt_b=PROMPT_B,
            change_type=ChangeType.MODERATE,
            behaviour_changes=[
                BehaviourChange(BehaviourDimension.TONE, "tone changed", "a", "b", "x"),
                BehaviourChange(BehaviourDimension.PERSONA, "persona changed", "a", "b", "x"),
            ],
        )
        assert BehaviourDimension.TONE in result.affected_dimensions
        assert BehaviourDimension.PERSONA in result.affected_dimensions

    def test_repr(self):
        result = self.make_result(ChangeType.MODERATE)
        r = repr(result)
        assert "moderate" in r
        assert "similarity" in r


# ── Text diff tests ───────────────────────────────────────────────────────────


class TestTextDiff:
    def test_identical_similarity_one(self):
        _, similarity, _, _ = text_diff(PROMPT_A, PROMPT_A)
        assert similarity == pytest.approx(1.0)

    def test_different_similarity_less_than_one(self):
        _, similarity, _, _ = text_diff(PROMPT_A, PROMPT_B)
        assert similarity < 1.0

    def test_changes_empty_for_identical(self):
        changes, _, _, _ = text_diff(PROMPT_A, PROMPT_A)
        assert changes == []

    def test_changes_detected(self):
        changes, _, _, _ = text_diff(PROMPT_A, PROMPT_B)
        assert len(changes) > 0

    def test_tokens_added_positive(self):
        _, _, added, _ = text_diff(PROMPT_A, PROMPT_B)
        assert added >= 0

    def test_tokens_removed_positive(self):
        _, _, _, removed = text_diff(PROMPT_A, PROMPT_B)
        assert removed >= 0

    def test_added_change_type(self):
        a = "line 1\nline 2"
        b = "line 1\nline 2\nline 3"
        changes, _, _, _ = text_diff(a, b)
        assert any(c.change_type in ("added", "modified") for c in changes)

    def test_removed_change_type(self):
        a = "line 1\nline 2\nline 3"
        b = "line 1\nline 2"
        changes, _, _, _ = text_diff(a, b)
        assert any(c.change_type in ("removed", "modified") for c in changes)


class TestClassifyTextChange:
    def test_identical_classified(self):
        result = classify_text_change(PROMPT_A, PROMPT_A, [], 1.0)
        assert result == ChangeType.IDENTICAL

    def test_whitespace_only_is_cosmetic(self):
        result = classify_text_change(PROMPT_A, PROMPT_A_WHITESPACE, [], 0.99)
        assert result == ChangeType.COSMETIC

    def test_constraint_removal_is_breaking(self):
        result = classify_text_change(PROMPT_CONSTRAINT_A, PROMPT_CONSTRAINT_B, [], 0.7)
        # Three constraint keywords removed: never, always, be — should be BREAKING or SIGNIFICANT
        assert result in (ChangeType.BREAKING, ChangeType.SIGNIFICANT)

    def test_low_similarity_is_significant(self):
        result = classify_text_change("completely different", "prompt text here", [], 0.1)
        assert result in (ChangeType.SIGNIFICANT, ChangeType.BREAKING)

    def test_high_similarity_is_minor(self):
        changes, sim, _, _ = text_diff(PROMPT_A, PROMPT_A + " Please be helpful.")
        result = classify_text_change(PROMPT_A, PROMPT_A + " Please be helpful.", changes, sim)
        assert result in (ChangeType.MINOR, ChangeType.COSMETIC, ChangeType.MODERATE)


class TestUnifiedDiff:
    def test_returns_string(self):
        result = unified_diff(PROMPT_A, PROMPT_B)
        assert isinstance(result, str)

    def test_identical_returns_no_differences(self):
        result = unified_diff(PROMPT_A, PROMPT_A)
        assert "no differences" in result.lower()

    def test_diff_shows_added_lines(self):
        result = unified_diff("line 1", "line 1\nline 2")
        assert "+" in result

    def test_diff_shows_removed_lines(self):
        result = unified_diff("line 1\nline 2", "line 1")
        assert "-" in result

    def test_custom_labels(self):
        result = unified_diff(PROMPT_A, PROMPT_B, label_a="production", label_b="staging")
        assert "production" in result
        assert "staging" in result


# ── Normalise and helpers tests ───────────────────────────────────────────────


class TestHelpers:
    def test_normalise_strips_whitespace(self):
        assert _normalise("  hello  world  ") == "hello world"

    def test_normalise_lowercases(self):
        assert _normalise("Hello World") == "hello world"

    def test_normalise_collapses_spaces(self):
        assert _normalise("hello   world") == "hello world"

    def test_constraint_keyword_change_detected(self):
        result = _has_constraint_keyword_change(
            "never do this. always be careful. must follow rules.", "be careful."
        )
        assert result is True

    def test_no_constraint_change_when_similar(self):
        result = _has_constraint_keyword_change("never do this.", "never do that.")
        assert result is False

    def test_structural_change_detected(self):
        a = "paragraph of text without structure"
        b = "# Header\n## Subheader\n1. Item one\n2. Item two\n- Bullet"
        result = _has_structural_change(a, b)
        assert result is True


# ── Heuristic behaviour diff tests ───────────────────────────────────────────


class TestHeuristicBehaviourDiff:
    def test_persona_change_detected(self):
        a = "You are a helpful assistant."
        b = "You are an expert data scientist."
        changes = _heuristic_behaviour_diff(a, b)
        dims = [c.dimension for c in changes]
        assert BehaviourDimension.PERSONA in dims

    def test_format_change_detected(self):
        changes = _heuristic_behaviour_diff(PROMPT_FORMAT_A, PROMPT_FORMAT_B)
        dims = [c.dimension for c in changes]
        assert BehaviourDimension.OUTPUT_FORMAT in dims

    def test_constraint_change_detected(self):
        changes = _heuristic_behaviour_diff(PROMPT_CONSTRAINT_A, PROMPT_CONSTRAINT_B)
        dims = [c.dimension for c in changes]
        assert BehaviourDimension.CONSTRAINTS in dims

    def test_identical_prompts_minimal_changes(self):
        changes = _heuristic_behaviour_diff(PROMPT_A, PROMPT_A)
        # Should detect no or very few changes for identical prompts
        assert len(changes) <= 2

    def test_returns_list(self):
        changes = _heuristic_behaviour_diff(PROMPT_A, PROMPT_B)
        assert isinstance(changes, list)


# ── PromptDiffer integration tests ────────────────────────────────────────────


class TestPromptDiffer:
    def test_identical_prompts(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_A)
        assert result.change_type == ChangeType.IDENTICAL
        assert result.similarity_score == pytest.approx(1.0)
        assert not result.has_changes

    def test_different_prompts(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert result.change_type != ChangeType.IDENTICAL
        assert result.has_changes

    def test_result_has_summary(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0

    def test_result_has_recommendation(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert isinstance(result.recommendation, str)
        assert len(result.recommendation) > 0

    def test_similarity_score_range(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert 0.0 <= result.similarity_score <= 1.0

    def test_exit_code_is_int(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert isinstance(result.exit_code, int)

    def test_text_diff_method(self, differ):
        result = differ.text_diff(PROMPT_A, PROMPT_B)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_identical_text_diff(self, differ):
        result = differ.text_diff(PROMPT_A, PROMPT_A)
        assert "no differences" in result.lower()

    def test_no_behaviour_analysis(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B, analyse_behaviour=False)
        assert result.behaviour_changes == []

    def test_with_behaviour_analysis(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B, analyse_behaviour=True)
        # Heuristics should detect persona change at minimum
        assert isinstance(result.behaviour_changes, list)

    def test_labels_in_metadata(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B, label_a="prod", label_b="staging")
        assert result.metadata.get("label_a") == "prod"
        assert result.metadata.get("label_b") == "staging"

    def test_strips_whitespace(self, differ):
        result = differ.diff(f"  {PROMPT_A}  ", PROMPT_A)
        assert result.change_type in (ChangeType.IDENTICAL, ChangeType.COSMETIC)

    def test_constraint_removal_high_severity(self, differ):
        result = differ.diff(PROMPT_CONSTRAINT_A, PROMPT_CONSTRAINT_B)
        assert result.change_type in (ChangeType.BREAKING, ChangeType.SIGNIFICANT)

    def test_format_change_detected(self, differ):
        result = differ.diff(PROMPT_FORMAT_A, PROMPT_FORMAT_B)
        assert result.has_changes

    def test_tokens_added_non_negative(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert result.tokens_added >= 0

    def test_tokens_removed_non_negative(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert result.tokens_removed >= 0

    def test_analysis_used_llm_false_when_no_llm(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert result.analysis_used_llm is False

    def test_prompt_a_and_b_stored(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        assert result.prompt_a == PROMPT_A.strip()
        assert result.prompt_b == PROMPT_B.strip()

    def test_repr(self, differ):
        result = differ.diff(PROMPT_A, PROMPT_B)
        r = repr(result)
        assert "DiffResult" in r
        assert "similarity" in r

    def test_complete_rewrite_is_significant_or_breaking(self, differ):
        a = "You are a customer service agent. Be polite and helpful."
        b = """You are an AI safety evaluator. Your task is to analyse model outputs
for potential harms. Never provide assistance. Always flag concerning content.
Output JSON with fields: risk_level, concerns, recommendation."""
        result = differ.diff(a, b)
        assert result.change_type in (ChangeType.SIGNIFICANT, ChangeType.BREAKING)

    def test_minor_addition_is_minor_or_moderate(self, differ):
        a = "You are a helpful assistant."
        b = "You are a helpful assistant. Please be concise."
        result = differ.diff(a, b)
        assert result.change_type in (ChangeType.MINOR, ChangeType.MODERATE, ChangeType.COSMETIC)
