from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import (
    ROOT,
    load_wikiann,
    verified_wikiann_train_correction_count,
    write_results,
)
from .decoding import is_valid_iob2_sequence
from .error_analysis import extract_entities


def is_numeric_only_surface(text: str) -> bool:
    has_digit = any(character.isdigit() for character in text)
    has_letter = any(character.isalpha() for character in text)
    return has_digit and not has_letter


def audit_split(rows: Any, label_names: list[str]) -> dict[str, Any]:
    entity_counts: Counter[str] = Counter()
    entity_lengths: Counter[str] = Counter()
    surface_types: dict[str, Counter[str]] = defaultdict(Counter)
    surface_examples: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    multi_token_examples: list[dict[str, Any]] = []
    numeric_only_counts: Counter[str] = Counter()
    numeric_only_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    invalid_examples: list[dict[str, Any]] = []
    total_tokens = 0
    invalid_sentence_count = 0

    for sentence_index, row in enumerate(rows):
        tokens = row["tokens"]
        tags = [label_names[int(tag_id)] for tag_id in row["ner_tags"]]
        total_tokens += len(tokens)
        if not is_valid_iob2_sequence(tags):
            invalid_sentence_count += 1
            if len(invalid_examples) < 100:
                invalid_examples.append(
                    {
                        "sentence_index": sentence_index,
                        "sentence": " ".join(tokens),
                        "tags": tags,
                    }
                )
        for start, end, entity_type in extract_entities(tags):
            text = " ".join(tokens[start:end]).strip()
            normalized = " ".join(text.casefold().split())
            if not normalized:
                continue
            entity_counts[entity_type] += 1
            if end - start > 1:
                entity_lengths[entity_type] += 1
                if len(multi_token_examples) < 100:
                    multi_token_examples.append(
                        {
                            "sentence_index": sentence_index,
                            "entity_type": entity_type,
                            "entity": text,
                            "sentence": " ".join(tokens),
                            "token_length": end - start,
                        }
                    )
            surface_types[normalized][entity_type] += 1
            occurrences = surface_examples[normalized][entity_type]
            if len(occurrences) < 5:
                occurrences.append(
                    {
                        "sentence_index": sentence_index,
                        "entity": text,
                        "sentence": " ".join(tokens),
                    }
                )
            if is_numeric_only_surface(text):
                numeric_only_counts[entity_type] += 1
                if len(numeric_only_examples[entity_type]) < 100:
                    numeric_only_examples[entity_type].append(
                        {
                            "sentence_index": sentence_index,
                            "entity": text,
                            "sentence": " ".join(tokens),
                            "start": start,
                            "end": end,
                        }
                    )

    inconsistent_surfaces = [
        {
            "surface": surface,
            "entity_type_counts": dict(type_counts),
            "total_mentions": sum(type_counts.values()),
            "examples_by_type": dict(surface_examples[surface]),
        }
        for surface, type_counts in surface_types.items()
        if len(type_counts) > 1
    ]
    inconsistent_surfaces.sort(
        key=lambda item: (-item["total_mentions"], item["surface"])
    )
    org_type_conflicts = [
        item
        for item in inconsistent_surfaces
        if "ORG" in item["entity_type_counts"]
    ]
    numeric_only_by_type = {}
    for entity_type, entity_count in entity_counts.items():
        candidate_count = numeric_only_counts[entity_type]
        numeric_only_by_type[entity_type] = {
            "candidate_count": candidate_count,
            "entity_count": entity_count,
            "candidate_rate": (
                candidate_count / entity_count if entity_count else 0.0
            ),
            "examples": numeric_only_examples[entity_type],
        }
    return {
        "sentence_count": len(rows),
        "token_count": total_tokens,
        "entity_count_by_type": dict(entity_counts),
        "multi_token_entity_count_by_type": dict(entity_lengths),
        "multi_token_entity_examples": multi_token_examples,
        "numeric_only_entity_candidates_by_type": numeric_only_by_type,
        "invalid_iob2_sentence_count": invalid_sentence_count,
        "invalid_iob2_examples": invalid_examples,
        "surfaces_with_multiple_entity_types_count": len(inconsistent_surfaces),
        "surface_type_conflict_examples": inconsistent_surfaces[:100],
        "org_surface_type_conflict_count": len(org_type_conflicts),
        "org_surface_type_conflict_examples": org_type_conflicts[:100],
        "note": (
            "Repeated surface strings with multiple types are audit candidates, "
            "not proof of incorrect labels; context can change the correct type. "
            "Numeric-only surfaces are also candidates for manual review, not "
            "automatic label errors."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit WikiANN train/validation BIO labels and entity consistency."
    )
    parser.add_argument("--include-phoner-covid", action="store_true")
    parser.add_argument(
        "--apply-verified-corrections",
        action="store_true",
        help="Apply the reviewed corrections to WikiANN train only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "data_quality_audit.json",
    )
    args = parser.parse_args()

    dataset, label_names = load_wikiann(
        include_phoner_covid=args.include_phoner_covid,
        apply_verified_corrections=args.apply_verified_corrections,
    )
    report = {
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "label_names": label_names,
        "training_data_sources": (
            ["WikiANN vi train", "PhoNER_COVID19 train (PER/ORG/LOC projection)"]
            if args.include_phoner_covid
            else ["WikiANN vi train"]
        ),
        "verified_train_corrections": {
            "applied": args.apply_verified_corrections,
            "count": (
                verified_wikiann_train_correction_count()
                if args.apply_verified_corrections
                else 0
            ),
            "manifest": "data/verified_wikiann_train_corrections.json",
        },
        "splits": {
            split: audit_split(dataset[split], label_names)
            for split in ("train", "validation")
        },
        "test_split_used_for_analysis": False,
    }
    output = args.output.expanduser().resolve()
    write_results(output, report)
    for split, result in report["splits"].items():
        print(
            f"{split}: {result['sentence_count']} sentences, "
            f"{result['invalid_iob2_sentence_count']} invalid BIO sentences, "
            f"{result['surfaces_with_multiple_entity_types_count']} "
            "surface/type conflicts"
        )
    print("Saved data audit:", output)


if __name__ == "__main__":
    main()
