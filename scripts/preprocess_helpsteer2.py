#!/usr/bin/env python3
"""Prepare leakage-audited HelpSteer2-Preference data and nested sample budgets.

The Hugging Face preference configuration has one physical 'train' split, but
individual records include 'split' == 'train' or 'validation'.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

DEFAULT_BUDGETS = (250, 500, 1000, 2000, 4000)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def norm(text: str) -> str:
    """Normalize spacing for conservative, exact-style duplicate checking."""
    return re.sub(r"\s+", " ", text).strip()


def digest(*parts: str) -> str:
    """Compute a stable SHA-256 identifier for the supplied input."""
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def pair_key(prompt: str, a: str, b: str) -> str:
    """Order-invariant ID for exact duplicate prompt/response pairs."""
    return digest(norm(prompt), *sorted((norm(a), norm(b))))


def convert(row: dict[str, Any]) -> dict[str, Any]:
    """Validate original schema and produce a chosen/rejected BT example."""
    for col in ("prompt", "response_1", "response_2", "split", "preference_strength"):
        if col not in row:
            raise ValueError(f"Missing column {col!r}; available: {list(row)}")
    prompt, r1, r2 = (row[k] for k in ("prompt", "response_1", "response_2"))
    if not all(isinstance(x, str) and x.strip() for x in (prompt, r1, r2)):
        raise ValueError("Prompt/responses must be nonempty strings")
    if norm(r1) == norm(r2):
        raise ValueError("Responses are identical")
    split = row["split"]
    # Official preference rows use 'val'; canonicalize before overlap auditing.
    if split == "val":
        split = "validation"
    if split not in ("train", "validation"):
        raise ValueError(f"Unexpected official split: {split!r}")
    s = row["preference_strength"]
    if isinstance(s, bool) or not isinstance(s, int) or s not in range(-3, 4):
        raise ValueError(f"Unexpected preference_strength: {s!r}")
    # NVIDIA convention: negative means response_1 preferred.
    chosen, rejected = (r1, r2) if s < 0 else (r2, r1)
    return {
        "pair_id": pair_key(prompt, r1, r2),
        "prompt_id": digest(norm(prompt)),
        "prompt": prompt,
        "chosen": chosen if s != 0 else None,
        "rejected": rejected if s != 0 else None,
        "response_1": r1,
        "response_2": r2,
        "preference_strength": s,
        "magnitude": abs(s),
        "source_split": split,
    }


def load_records(local_jsonl: Path | None) -> list[dict[str, Any]]:
    """Load local JSONL/JSONL.GZ or the official HF preference directory."""
    if local_jsonl:
        import gzip
        opener = gzip.open if local_jsonl.suffix == ".gz" else open
        with opener(local_jsonl, "rt", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` or provide --input-jsonl") from exc
    return list(load_dataset("nvidia/HelpSteer2", data_dir="preference")["train"])


def clean_rows(source: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Filter malformed rows and conflicts, dedup without crossing official split."""
    counts: Counter[str] = Counter()
    by_pair: dict[str, dict[str, Any]] = {}
    conflicted: set[str] = set()
    for row in source:
        counts["raw"] += 1
        try:
            obj = convert(row)
        except ValueError:
            counts["invalid"] += 1
            continue
        key = obj["pair_id"]
        old = by_pair.get(key)
        if old is not None:
            # Reverse pair order flips the meaning of signed strength.
            old_first = norm(old["response_1"])
            new_first = norm(obj["response_1"])
            effective_new_strength = obj["preference_strength"] * (1 if old_first == new_first else -1)
            if old["source_split"] != obj["source_split"] or old["preference_strength"] != effective_new_strength:
                conflicted.add(key)
                counts["conflicting_duplicates"] += 1
            else:
                counts["exact_duplicates"] += 1
            continue
        by_pair[key] = obj
    for key in conflicted:
        by_pair.pop(key, None)
    counts["conflicted_pair_ids_removed"] = len(conflicted)
    rows = list(by_pair.values())
    ties = [x for x in rows if x["preference_strength"] == 0]
    usable = [x for x in rows if x["preference_strength"] != 0]
    counts["ties_retained_separately"] = len(ties)
    counts["eligible_before_overlap_audit"] = len(usable)
    return usable, ties, dict(counts)


def split_rows(rows: list[dict[str, Any]], test_fraction: float, seed: int):
    """Keep official validation; split original train by whole prompt groups."""
    original_train = [r for r in rows if r["source_split"] == "train"]
    validation = [r for r in rows if r["source_split"] == "validation"]
    validation_prompts = {r["prompt_id"] for r in validation}
    # Eliminate cross-official-split prompt overlaps rather than leak them.
    dropped = [r for r in original_train if r["prompt_id"] in validation_prompts]
    original_train = [r for r in original_train if r["prompt_id"] not in validation_prompts]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in original_train:
        groups[r["prompt_id"]].append(r)
    ids = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if len(ids) < 2:
        raise ValueError("Need at least two unique original-training prompts to create a test split")
    n_test = max(1, min(len(ids) - 1, round(len(ids) * test_fraction)))
    test_ids = set(ids[:n_test])
    train = [r for id_ in ids if id_ not in test_ids for r in groups[id_]]
    test = [r for id_ in ids if id_ in test_ids for r in groups[id_]]
    assert {r["prompt_id"] for r in train}.isdisjoint({r["prompt_id"] for r in test})
    assert {r["prompt_id"] for r in train}.isdisjoint(validation_prompts)
    assert {r["prompt_id"] for r in test}.isdisjoint(validation_prompts)
    return train, validation, test, len(dropped)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write one JSON object per line in the supplied order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(source: list[dict[str, Any]], out_dir: Path, test_fraction: float,
          split_seed: int, budgets: tuple[int, ...], seeds: tuple[int, ...]) -> dict[str, Any]:
    """Produce fixed partitions, nested seed-specific budgets and audit manifest."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must lie strictly between zero and one")
    if not budgets or any(b < 1 for b in budgets) or not seeds:
        raise ValueError("Budgets must be positive and seeds cannot be empty")
    cleaned, ties, counts = clean_rows(source)
    train, validation, test, dropped = split_rows(cleaned, test_fraction, split_seed)
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        write_jsonl(out_dir / f"{name}.jsonl", sorted(rows, key=lambda x: x["pair_id"]))
    write_jsonl(out_dir / "ties_descriptive.jsonl", sorted(ties, key=lambda x: x["pair_id"]))
    sizes: dict[str, dict[str, int]] = {}
    for seed in seeds:
        # Independent seed-specific permutations. Prefixes guarantee nesting.
        ids = sorted(r["pair_id"] for r in train)
        random.Random(seed).shuffle(ids)
        by_id = {r["pair_id"]: r for r in train}
        sizes[str(seed)] = {}
        for target in sorted(set(budgets)):
            take = min(target, len(ids))
            subset = [by_id[id_] for id_ in ids[:take]]
            write_jsonl(out_dir / "subsets" / f"seed_{seed}" / f"budget_{target}.jsonl", subset)
            sizes[str(seed)][str(target)] = take
    manifest = {
        "dataset": "nvidia/HelpSteer2", "config": "preference",
        "original_partition_field": "split", "split_seed": split_seed,
        "test_fraction_of_original_train_prompts": test_fraction,
        "budgets_requested": list(budgets), "seeds": list(seeds),
        "counting_notes": "Test fraction is by prompt groups, not pairs. Seed subsets sample pairs without replacement.",
        "source_counts": counts,
        "official_train_pairs_dropped_for_validation_prompt_overlap": dropped,
        "partition_sizes": {"train": len(train), "validation": len(validation), "test": len(test), "ties": len(ties)},
        "strength_counts": {name: dict(sorted(Counter(str(r["magnitude"]) for r in rows).items()))
                            for name, rows in (("train", train), ("validation", validation), ("test", test))},
        "actual_subset_sizes": sizes,
        "weighting": "For alpha in [0,0.5,1,1.5,2], use magnitude**alpha / mean_train_subset(magnitude**alpha).",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    """Parse command-line options and run the workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-jsonl", type=Path, help="Offline source .jsonl or .jsonl.gz (optional)")
    p.add_argument("--out-dir", type=Path, default=Path("data/processed/helpsteer2"))
    p.add_argument("--test-fraction", type=float, default=0.20)
    p.add_argument("--split-seed", type=int, default=329)
    p.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    a = p.parse_args()
    source = load_records(a.input_jsonl)
    manifest = build(source, a.out_dir, a.test_fraction, a.split_seed,
                     tuple(a.budgets), tuple(a.seeds))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
