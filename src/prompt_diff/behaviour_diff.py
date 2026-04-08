"""
Behavioural diff — uses an LLM to analyse what changed in terms of
tone, persona, task, constraints, output format, and safety guardrails.

Falls back gracefully if no API key is available.
"""

from __future__ import annotations

import json
import re

from prompt_diff.models import BehaviourChange, BehaviourDimension, ChangeType


def behaviour_diff(prompt_a: str, prompt_b: str) -> list[BehaviourChange]:
    """
    Analyse behavioural differences between two prompts using an LLM.

    Requires ANTHROPIC_API_KEY environment variable.
    Falls back to heuristic analysis if API is unavailable.

    Args:
        prompt_a: Original prompt
        prompt_b: New prompt

    Returns:
        List of BehaviourChange objects describing what changed
    """
    try:
        from anthropic import Anthropic

        client = Anthropic()
        return _llm_behaviour_diff(client, prompt_a, prompt_b)
    except ImportError:
        return _heuristic_behaviour_diff(prompt_a, prompt_b)
    except Exception:
        return _heuristic_behaviour_diff(prompt_a, prompt_b)


def _llm_behaviour_diff(client, prompt_a: str, prompt_b: str) -> list[BehaviourChange]:
    """Use Claude to identify behavioural changes."""

    analysis_prompt = f"""You are an expert prompt engineer. Analyse the differences between these two LLM prompts and identify behavioural changes.

ORIGINAL PROMPT (v1):
{prompt_a}

NEW PROMPT (v2):
{prompt_b}

Identify changes across these dimensions:
- tone: Communication style (formal/informal, friendly/authoritative, verbose/concise)
- persona: The role or identity the LLM is asked to play
- task: What the LLM is asked to do
- constraints: Rules the LLM must follow (what it can/cannot do)
- output_format: How the output should be structured or formatted
- safety_guardrails: Safety rules, refusal behaviours, content restrictions
- context: Background information or context provided
- examples: Few-shot examples included

For each dimension that changed, return a JSON entry.
Return ONLY a JSON array. No preamble, no explanation.

Format:
[
  {{
    "dimension": "tone",
    "description": "one sentence describing what changed",
    "old_value": "description of old behaviour",
    "new_value": "description of new behaviour",
    "impact": "expected impact on LLM outputs",
    "severity": "cosmetic|minor|moderate|significant|breaking"
  }}
]

If nothing changed in a dimension, omit it. Return [] if no meaningful changes."""

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1000,
        messages=[{"role": "user", "content": analysis_prompt}],
    )

    raw = response.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()

    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return _heuristic_behaviour_diff(prompt_a, prompt_b)

    changes = []
    severity_map = {
        "cosmetic": ChangeType.COSMETIC,
        "minor": ChangeType.MINOR,
        "moderate": ChangeType.MODERATE,
        "significant": ChangeType.SIGNIFICANT,
        "breaking": ChangeType.BREAKING,
    }

    for item in items:
        try:
            dim = BehaviourDimension(item.get("dimension", "task"))
            severity = severity_map.get(item.get("severity", "moderate"), ChangeType.MODERATE)
            changes.append(
                BehaviourChange(
                    dimension=dim,
                    description=item.get("description", ""),
                    old_value=item.get("old_value", ""),
                    new_value=item.get("new_value", ""),
                    impact=item.get("impact", ""),
                    severity=severity,
                )
            )
        except (ValueError, KeyError):
            continue

    return changes


def _heuristic_behaviour_diff(prompt_a: str, prompt_b: str) -> list[BehaviourChange]:
    """
    Keyword-based heuristic analysis when LLM is unavailable.
    Less accurate but works with zero dependencies.
    """
    changes = []
    a_lower = prompt_a.lower()
    b_lower = prompt_b.lower()

    # Tone indicators
    formal_words = {"formal", "professional", "academic", "technical", "concise"}
    informal_words = {"friendly", "casual", "conversational", "warm", "approachable"}
    a_formal = bool(formal_words & set(a_lower.split()))
    b_formal = bool(formal_words & set(b_lower.split()))
    a_informal = bool(informal_words & set(a_lower.split()))
    b_informal = bool(informal_words & set(b_lower.split()))

    if (a_formal != b_formal) or (a_informal != b_informal):
        changes.append(
            BehaviourChange(
                dimension=BehaviourDimension.TONE,
                description="Tone indicators changed",
                old_value="formal" if a_formal else ("informal" if a_informal else "unspecified"),
                new_value="formal" if b_formal else ("informal" if b_informal else "unspecified"),
                impact="May change communication style of responses",
                severity=ChangeType.MINOR,
            )
        )

    # Persona (role) changes
    role_patterns = [
        r"you are (?:a|an) ([\w\s]+)",
        r"act as (?:a|an) ([\w\s]+)",
        r"your role is ([\w\s]+)",
    ]
    roles_a = _extract_patterns(prompt_a, role_patterns)
    roles_b = _extract_patterns(prompt_b, role_patterns)
    if roles_a != roles_b:
        changes.append(
            BehaviourChange(
                dimension=BehaviourDimension.PERSONA,
                description="LLM persona/role changed",
                old_value=", ".join(roles_a) if roles_a else "not specified",
                new_value=", ".join(roles_b) if roles_b else "not specified",
                impact="Will change how the LLM frames its responses",
                severity=ChangeType.MODERATE,
            )
        )

    # Output format changes
    format_keywords = {
        "json",
        "markdown",
        "bullet",
        "numbered",
        "table",
        "list",
        "paragraph",
        "xml",
        "csv",
    }
    formats_a = format_keywords & set(a_lower.split())
    formats_b = format_keywords & set(b_lower.split())
    if formats_a != formats_b:
        changes.append(
            BehaviourChange(
                dimension=BehaviourDimension.OUTPUT_FORMAT,
                description="Output format instructions changed",
                old_value=", ".join(formats_a) if formats_a else "unspecified",
                new_value=", ".join(formats_b) if formats_b else "unspecified",
                impact="Will change the structure of LLM outputs",
                severity=ChangeType.MODERATE,
            )
        )

    # Constraint changes
    constraint_words = {"never", "always", "must", "forbidden", "prohibited", "only", "strictly"}
    constraints_a = constraint_words & set(a_lower.split())
    constraints_b = constraint_words & set(b_lower.split())
    removed = constraints_a - constraints_b
    added = constraints_b - constraints_a

    if removed or added:
        severity = ChangeType.SIGNIFICANT if removed else ChangeType.MODERATE
        changes.append(
            BehaviourChange(
                dimension=BehaviourDimension.CONSTRAINTS,
                description="Constraint keywords changed",
                old_value=f"keywords: {', '.join(removed)}" if removed else "none removed",
                new_value=f"keywords: {', '.join(added)}" if added else "none added",
                impact="May change what the LLM will or won't do",
                severity=severity,
            )
        )

    return changes


def _extract_patterns(text: str, patterns: list[str]) -> list[str]:
    """Extract matches from a list of regex patterns."""
    results = []
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        results.extend(m.strip()[:30] for m in matches)
    return list(set(results))
