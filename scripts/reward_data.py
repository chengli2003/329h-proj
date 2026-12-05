"""Shared input formatting, JSONL loading, and split validation."""

import json
from pathlib import Path
from typing import Any


INPUT_TEMPLATE = "Prompt:\n{prompt}\n\nResponse:\n{response}"


def format_input(prompt: str, response: str) -> str:
    """Use identical formatting for both candidates; never include labels."""
    for name, value in (("prompt", prompt), ("response", response)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    return INPUT_TEMPLATE.format(prompt=prompt, response=response)


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Read JSONL objects and report malformed records with their line numbers."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def validate_splits(partitions: dict[str, list[dict]], subset: list[dict], budget: int):
    """Check whole partitions, not just the sampled training comparisons."""
    for name, rows in partitions.items():
        if not rows:
            raise ValueError(f"{name} is empty; use the corrected validation data")
        ids = [r["pair_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate pair IDs in {name}")
        for row in rows:
            expected = "train" if name in ("train", "test") else "validation"
            if row["source_split"] != expected:
                raise ValueError(f"Unexpected source split in {name}")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        # Recompute normalized prompts instead of trusting prompt_id alone.
        lp = {" ".join(r["prompt"].split()) for r in partitions[left]}
        rp = {" ".join(r["prompt"].split()) for r in partitions[right]}
        if lp & rp:
            raise ValueError(f"Prompt leakage between {left} and {right}")
    if len(subset) != budget or len({r["pair_id"] for r in subset}) != budget:
        raise ValueError(f"Expected exactly {budget} distinct training comparisons")
    by_id = {r["pair_id"]: r for r in partitions["train"]}
    if any(by_id.get(r["pair_id"]) != r for r in subset):
        raise ValueError("Budget subset does not match the training partition")
