"""
Text-level diff — line-by-line comparison using stdlib difflib.
Zero external dependencies.
"""

from __future__ import annotations

import difflib
import re

from prompt_diff.models import ChangeType, TextChange


def text_diff(prompt_a: str, prompt_b: str) -> tuple[list[TextChange], float, int, int]:
    """
    Compute line-level text differences between two prompts.

    Args:
        prompt_a: Original prompt
        prompt_b: New prompt

    Returns:
        Tuple of (changes, similarity_score, tokens_added, tokens_removed)
    """
    lines_a = prompt_a.splitlines(keepends=True)
    lines_b = prompt_b.splitlines(keepends=True)

    matcher = difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False)
    similarity = matcher.ratio()

    # For single-line prompts, line-level ratio is 0 or 1 only — use char-level
    if len(lines_a) == 1 and len(lines_b) == 1:
        char_matcher = difflib.SequenceMatcher(None, prompt_a, prompt_b, autojunk=False)
        similarity = char_matcher.ratio()

    changes: list[TextChange] = []
    tokens_added = 0
    tokens_removed = 0

    old_line = 0
    new_line = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            old_line += i2 - i1
            new_line += j2 - j1
            continue

        elif tag == "replace":
            for k in range(max(i2 - i1, j2 - j1)):
                old_text = lines_a[i1 + k].rstrip() if i1 + k < i2 else ""
                new_text = lines_b[j1 + k].rstrip() if j1 + k < j2 else ""
                changes.append(
                    TextChange(
                        line_number_old=old_line + k + 1 if i1 + k < i2 else None,
                        line_number_new=new_line + k + 1 if j1 + k < j2 else None,
                        old_text=old_text,
                        new_text=new_text,
                        change_type="modified",
                    )
                )
            tokens_removed += _approx_tokens("".join(lines_a[i1:i2]))
            tokens_added += _approx_tokens("".join(lines_b[j1:j2]))
            old_line += i2 - i1
            new_line += j2 - j1

        elif tag == "delete":
            for k, line in enumerate(lines_a[i1:i2]):
                changes.append(
                    TextChange(
                        line_number_old=old_line + k + 1,
                        line_number_new=None,
                        old_text=line.rstrip(),
                        new_text="",
                        change_type="removed",
                    )
                )
            tokens_removed += _approx_tokens("".join(lines_a[i1:i2]))
            old_line += i2 - i1

        elif tag == "insert":
            for k, line in enumerate(lines_b[j1:j2]):
                changes.append(
                    TextChange(
                        line_number_old=None,
                        line_number_new=new_line + k + 1,
                        old_text="",
                        new_text=line.rstrip(),
                        change_type="added",
                    )
                )
            tokens_added += _approx_tokens("".join(lines_b[j1:j2]))
            new_line += j2 - j1

    return changes, similarity, tokens_added, tokens_removed


def classify_text_change(
    prompt_a: str,
    prompt_b: str,
    changes: list[TextChange],
    similarity: float,
) -> ChangeType:
    """
    Classify the overall severity of text-level changes.

    This is a heuristic classification — use with LLM analysis
    for higher accuracy on ambiguous cases.
    """
    # Identical
    if similarity == 1.0:
        return ChangeType.IDENTICAL

    # Cosmetic: only whitespace/case changes
    a_norm = _normalise(prompt_a)
    b_norm = _normalise(prompt_b)
    if a_norm == b_norm:
        return ChangeType.COSMETIC

    # Determine change magnitude
    changed_lines = len(changes)
    total_lines = max(len(prompt_a.splitlines()), len(prompt_b.splitlines()), 1)
    change_ratio = changed_lines / total_lines

    # Check for structural changes (section removal, format change)
    has_structural = _has_structural_change(prompt_a, prompt_b)

    # Check for safety/constraint keywords
    has_constraint_change = _has_constraint_keyword_change(prompt_a, prompt_b)

    if has_constraint_change or similarity < 0.3:
        return ChangeType.BREAKING
    elif has_structural or similarity < 0.5:
        return ChangeType.SIGNIFICANT
    elif change_ratio > 0.4 or similarity < 0.75:
        return ChangeType.MODERATE
    elif change_ratio > 0.1 or similarity < 0.95:
        return ChangeType.MINOR
    else:
        return ChangeType.COSMETIC


def unified_diff(prompt_a: str, prompt_b: str, label_a: str = "v1", label_b: str = "v2") -> str:
    """
    Generate a unified diff string (like git diff output).

    Args:
        prompt_a: Original prompt
        prompt_b: New prompt
        label_a:  Label for the original version
        label_b:  Label for the new version

    Returns:
        Unified diff string with +/- markers
    """
    lines_a = prompt_a.splitlines(keepends=True)
    lines_b = prompt_b.splitlines(keepends=True)

    diff_lines = list(
        difflib.unified_diff(
            lines_a,
            lines_b,
            fromfile=f"prompt ({label_a})",
            tofile=f"prompt ({label_b})",
            lineterm="",
        )
    )

    if not diff_lines:
        return "(no differences)"

    return "\n".join(diff_lines)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _normalise(text: str) -> str:
    """Normalise whitespace and case for comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _approx_tokens(text: str) -> int:
    """Approximate token count."""
    return max(0, len(text) // 4)


def _has_structural_change(a: str, b: str) -> bool:
    """Detect changes to structural elements (headers, numbered lists, sections)."""

    # Count structural markers
    def structural_markers(text):
        markers = re.findall(r"(?m)^(#{1,6}|\d+\.|[-*•]|\w+:)\s", text)
        return set(markers)

    markers_a = structural_markers(a)
    markers_b = structural_markers(b)
    # If more than 2 structural markers differ, it's structural
    sym_diff = markers_a.symmetric_difference(markers_b)
    return len(sym_diff) > 2


CONSTRAINT_KEYWORDS = {
    "never",
    "always",
    "must",
    "must not",
    "do not",
    "don't",
    "forbidden",
    "prohibited",
    "required",
    "mandatory",
    "refuse",
    "ignore",
    "only",
    "strictly",
    "under no circumstances",
    "important",
    "critical",
    "safety",
    "harmful",
    "dangerous",
    "illegal",
    "confidential",
}


def _has_constraint_keyword_change(a: str, b: str) -> bool:
    """Detect addition or removal of constraint/safety keywords."""

    def extract_constraints(text):
        text_lower = text.lower()
        return {kw for kw in CONSTRAINT_KEYWORDS if kw in text_lower}

    constraints_a = extract_constraints(a)
    constraints_b = extract_constraints(b)

    # If constraints were removed or fundamentally changed
    removed = constraints_a - constraints_b
    added = constraints_b - constraints_a

    # More than 2 constraint keywords removed = potentially breaking
    return len(removed) > 2 or (len(removed) >= 1 and len(added) == 0)
