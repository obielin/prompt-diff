"""
prompt-diff CLI

Usage:
    prompt-diff v1.txt v2.txt
    prompt-diff v1.txt v2.txt --no-llm
    prompt-diff v1.txt v2.txt --json
    prompt-diff v1.txt v2.txt --exit-code   # returns exit code for CI
    echo "v1 text" | prompt-diff - v2.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="prompt-diff",
        description="Diff two LLM prompts at text, semantic, and behavioural levels.",
    )
    parser.add_argument("prompt_a", help="Original prompt (file path or '-' for stdin)")
    parser.add_argument("prompt_b", help="New prompt (file path)")
    parser.add_argument("--label-a", default="v1", help="Label for original prompt (default: v1)")
    parser.add_argument("--label-b", default="v2", help="Label for new prompt (default: v2)")
    parser.add_argument("--no-llm", action="store_true", help="Use heuristics only (no API call)")
    parser.add_argument("--no-behaviour", action="store_true", help="Skip behavioural analysis")
    parser.add_argument("--json", action="store_true", dest="json_output", help="Output as JSON")
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="Return non-zero exit code if changes detected (for CI pipelines)",
    )
    parser.add_argument(
        "--threshold",
        choices=["cosmetic", "minor", "moderate", "significant", "breaking"],
        default="minor",
        help="Minimum change level to trigger non-zero exit code (default: minor)",
    )

    args = parser.parse_args()

    # Read prompts
    if args.prompt_a == "-":
        text_a = sys.stdin.read()
    else:
        try:
            text_a = Path(args.prompt_a).read_text(encoding="utf-8")
        except FileNotFoundError:
            # Treat as literal text if not a file
            text_a = args.prompt_a

    try:
        text_b = Path(args.prompt_b).read_text(encoding="utf-8")
    except FileNotFoundError:
        text_b = args.prompt_b

    # Run diff
    from prompt_diff import PromptDiffer

    differ = PromptDiffer(use_llm=not args.no_llm)
    result = differ.diff(
        text_a,
        text_b,
        label_a=args.label_a,
        label_b=args.label_b,
        analyse_behaviour=not args.no_behaviour,
    )

    if args.json_output:
        output = {
            "change_type": result.change_type.value,
            "similarity_score": result.similarity_score,
            "tokens_added": result.tokens_added,
            "tokens_removed": result.tokens_removed,
            "summary": result.summary,
            "recommendation": result.recommendation,
            "requires_review": result.requires_review,
            "exit_code": result.exit_code,
            "text_changes": [
                {
                    "change_type": c.change_type,
                    "old_text": c.old_text,
                    "new_text": c.new_text,
                }
                for c in result.text_changes
            ],
            "behaviour_changes": [
                {
                    "dimension": bc.dimension.value,
                    "description": bc.description,
                    "old_value": bc.old_value,
                    "new_value": bc.new_value,
                    "impact": bc.impact,
                    "severity": bc.severity.value,
                }
                for bc in result.behaviour_changes
            ],
        }
        print(json.dumps(output, indent=2))
    else:
        # Human-readable output
        print(f"\n{'─' * 60}")
        print(f"prompt-diff: {args.label_a} → {args.label_b}")
        print(f"{'─' * 60}")
        print(f"Change type:   {result.change_type.value.upper()}")
        print(f"Similarity:    {result.similarity_score:.0%}")
        print(f"Tokens:        +{result.tokens_added} / -{result.tokens_removed}")

        if result.text_changes:
            print("\nText diff:")
            print(differ.text_diff(text_a, text_b))

        if result.behaviour_changes:
            print(f"\nBehavioural changes ({len(result.behaviour_changes)}):")
            for bc in result.behaviour_changes:
                print(f"  [{bc.severity.value.upper()}] {bc.dimension.value}: {bc.description}")
                if bc.impact:
                    print(f"    Impact: {bc.impact}")

        print(f"\nSummary: {result.summary}")
        print(f"Recommendation: {result.recommendation}")
        print()

    # Exit code handling for CI
    if args.exit_code:
        threshold_map = {
            "cosmetic": 0,
            "minor": 1,
            "moderate": 1,
            "significant": 2,
            "breaking": 3,
        }
        threshold_code = threshold_map.get(args.threshold, 1)
        if result.exit_code >= threshold_code:
            sys.exit(result.exit_code)


if __name__ == "__main__":
    main()
