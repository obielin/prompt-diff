"""
Main PromptDiffer — orchestrates text and behavioural diff.
"""

from __future__ import annotations

from prompt_diff.behaviour_diff import behaviour_diff
from prompt_diff.models import ChangeType, DiffResult
from prompt_diff.text_diff import classify_text_change, text_diff, unified_diff


class PromptDiffer:
    """
    Diff two LLM prompts at text, semantic, and behavioural levels.

    Example:
        from prompt_diff import PromptDiffer

        differ = PromptDiffer()

        result = differ.diff(
            prompt_a="You are a helpful assistant. Be concise.",
            prompt_b="You are an expert analyst. Provide detailed responses with citations.",
        )

        print(result.change_type)         # ChangeType.SIGNIFICANT
        print(result.summary)             # "Persona changed from assistant to analyst..."
        print(result.behaviour_changes)   # [BehaviourChange(persona: ...), ...]
        print(result.exit_code)           # 2 — review required
    """

    def __init__(
        self,
        use_llm: bool = True,
        model: str = "claude-opus-4-5",
    ) -> None:
        """
        Args:
            use_llm: Whether to use LLM for behavioural analysis.
                     Falls back to heuristics if False or if API unavailable.
            model:   Anthropic model to use for behavioural analysis.
        """
        self.use_llm = use_llm
        self.model = model

    def diff(
        self,
        prompt_a: str,
        prompt_b: str,
        label_a: str = "v1",
        label_b: str = "v2",
        analyse_behaviour: bool = True,
    ) -> DiffResult:
        """
        Diff two prompts and return a complete DiffResult.

        Args:
            prompt_a:           Original prompt
            prompt_b:           New prompt
            label_a:            Label for the original version (used in display)
            label_b:            Label for the new version
            analyse_behaviour:  Whether to run behavioural analysis
                                (requires ANTHROPIC_API_KEY if use_llm=True)

        Returns:
            DiffResult with text changes, behaviour changes, and metadata
        """
        prompt_a = prompt_a.strip()
        prompt_b = prompt_b.strip()

        # Step 1: Text diff
        text_changes, similarity, tokens_added, tokens_removed = text_diff(prompt_a, prompt_b)

        # Step 2: Classify change severity from text
        change_type = classify_text_change(prompt_a, prompt_b, text_changes, similarity)

        # Step 3: Behavioural analysis (if requested and prompts actually differ)
        behaviour_changes = []
        used_llm = False

        if analyse_behaviour and change_type != ChangeType.IDENTICAL:
            if self.use_llm:
                try:
                    behaviour_changes = behaviour_diff(prompt_a, prompt_b)
                    used_llm = True
                except Exception:
                    from prompt_diff.behaviour_diff import _heuristic_behaviour_diff

                    behaviour_changes = _heuristic_behaviour_diff(prompt_a, prompt_b)
            else:
                from prompt_diff.behaviour_diff import _heuristic_behaviour_diff

                behaviour_changes = _heuristic_behaviour_diff(prompt_a, prompt_b)

        # Step 4: Refine change_type based on behaviour analysis
        if behaviour_changes:
            max_severity = max(bc.severity.value for bc in behaviour_changes)
            # Upgrade change type if behaviour analysis found more severe changes
            severity_order = [ct.value for ct in ChangeType]
            current_idx = severity_order.index(change_type.value)
            behaviour_ct = ChangeType(max_severity)
            behaviour_idx = severity_order.index(behaviour_ct.value)
            if behaviour_idx > current_idx:
                change_type = behaviour_ct

        # Step 5: Generate summary and recommendation
        summary = self._generate_summary(
            change_type, text_changes, behaviour_changes, similarity, tokens_added, tokens_removed
        )
        recommendation = self._generate_recommendation(change_type, behaviour_changes)

        return DiffResult(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            change_type=change_type,
            text_changes=text_changes,
            behaviour_changes=behaviour_changes,
            summary=summary,
            recommendation=recommendation,
            tokens_added=tokens_added,
            tokens_removed=tokens_removed,
            similarity_score=round(similarity, 4),
            analysis_used_llm=used_llm,
            metadata={
                "label_a": label_a,
                "label_b": label_b,
                "prompt_a_length": len(prompt_a),
                "prompt_b_length": len(prompt_b),
            },
        )

    def text_diff(self, prompt_a: str, prompt_b: str) -> str:
        """
        Return a unified diff string (like git diff output).

        Useful for display in pull requests or terminals.
        """
        return unified_diff(prompt_a.strip(), prompt_b.strip())

    def _generate_summary(
        self,
        change_type: ChangeType,
        text_changes,
        behaviour_changes,
        similarity: float,
        tokens_added: int,
        tokens_removed: int,
    ) -> str:
        if change_type == ChangeType.IDENTICAL:
            return "No changes detected."

        if change_type == ChangeType.COSMETIC:
            return "Only cosmetic changes detected (whitespace/formatting). No behavioural impact expected."

        parts = []

        # Text change summary
        added = sum(1 for c in text_changes if c.change_type == "added")
        removed = sum(1 for c in text_changes if c.change_type == "removed")
        modified = sum(1 for c in text_changes if c.change_type == "modified")
        parts.append(
            f"{added} lines added, {removed} lines removed, {modified} lines modified "
            f"(~{tokens_added} tokens added, ~{tokens_removed} removed, "
            f"similarity: {similarity:.0%})."
        )

        # Behaviour summary
        if behaviour_changes:
            dims = [bc.dimension.value for bc in behaviour_changes]
            parts.append(f"Behavioural changes detected in: {', '.join(dims)}.")
            for bc in behaviour_changes[:3]:  # top 3
                parts.append(f"• {bc.dimension.value.title()}: {bc.description}")

        return " ".join(parts)

    def _generate_recommendation(self, change_type: ChangeType, behaviour_changes) -> str:
        if change_type == ChangeType.IDENTICAL:
            return "No action required."
        if change_type == ChangeType.COSMETIC:
            return "Safe to deploy. No review needed."
        if change_type == ChangeType.MINOR:
            return "Review recommended. Run output tests on key use cases before deploying."

        affected = [bc.dimension.value for bc in behaviour_changes]
        parts = ["Review required before deploying."]

        if "safety_guardrails" in affected:
            parts.append("⚠ Safety guardrails changed — mandatory review.")
        if "constraints" in affected:
            parts.append("Constraint changes detected — verify LLM still refuses as expected.")
        if "persona" in affected:
            parts.append("Persona changed — test that tone and framing still match requirements.")
        if "output_format" in affected:
            parts.append("Output format changed — update any downstream parsers.")

        if change_type == ChangeType.BREAKING:
            parts.append("🔴 Breaking changes — do not deploy without full regression testing.")

        return " ".join(parts)
