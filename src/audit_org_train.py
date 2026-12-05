from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import ROOT, load_wikiann, write_results
from .error_analysis import extract_entities


def normalize_surface(text: str) -> str:
    return " ".join(text.casefold().split())


def is_numeric_only(text: str) -> bool:
    return any(char.isdigit() for char in text) and not any(
        char.isalpha() for char in text
    )


def candidate_reasons(
    tokens: list[str],
    surface: str,
    cross_type_counts: dict[str, int],
) -> list[str]:
    reasons: list[str] = []

    if is_numeric_only(surface):
        reasons.append("numeric_only_org")
    elif any(char.isdigit() for char in surface) and any(
        char.isalpha() for char in surface
    ):
        reasons.append("mixed_letters_and_digits")

    if cross_type_counts.get(normalize_surface(surface), 0) > 1:
        reasons.append("same_surface_has_multiple_entity_types")

    # These are review signals only. They are not automatic evidence of a bad label.
    if len(tokens) == 1 and len(tokens[0]) <= 2:
        reasons.append("very_short_single_token")
    if len(tokens) == 1 and tokens[0].islower() and len(tokens[0]) >= 3:
        reasons.append("lowercase_single_token")

    if any(re.search(r"^[^\wÀ-ỹ]|[^\wÀ-ỹ]$", token, flags=re.UNICODE) for token in tokens):
        reasons.append("token_has_edge_punctuation")

    return reasons


def audit_org_train(rows: Any, label_names: list[str]) -> dict[str, Any]:
    all_mentions: list[dict[str, Any]] = []
    surface_types: dict[str, set[str]] = defaultdict(set)
    surface_counts: Counter[str] = Counter()
    org_type_counts: Counter[str] = Counter()

    for sentence_index, row in enumerate(rows):
        tokens = list(row["tokens"])
        tags = [label_names[int(tag_id)] for tag_id in row["ner_tags"]]

        for start, end, entity_type in extract_entities(tags):
            surface = " ".join(tokens[start:end]).strip()
            if not surface:
                continue

            normalized = normalize_surface(surface)
            surface_types[normalized].add(entity_type)
            surface_counts[normalized] += 1

            if entity_type == "ORG":
                org_type_counts["ORG_mentions"] += 1
                all_mentions.append(
                    {
                        "sentence_index": sentence_index,
                        "start": start,
                        "end": end,
                        "tokens": tokens[start:end],
                        "surface": surface,
                        "normalized_surface": normalized,
                        "sentence": " ".join(tokens),
                        "left_context": tokens[max(0, start - 8):start],
                        "right_context": tokens[end:end + 8],
                        "bio_tags": tags[start:end],
                        "token_length": end - start,
                    }
                )

    cross_type_counts = {
        surface: len(types)
        for surface, types in surface_types.items()
        if len(types) > 1
    }

    candidates: list[dict[str, Any]] = []
    for mention in all_mentions:
        reasons = candidate_reasons(
            mention["tokens"],
            mention["surface"],
            cross_type_counts,
        )
        if reasons:
            item = dict(mention)
            item["review_reasons"] = reasons
            item["other_entity_types_for_same_surface"] = sorted(
                surface_types[mention["normalized_surface"]] - {"ORG"}
            )
            item["surface_occurrence_count_all_types"] = surface_counts[
                mention["normalized_surface"]
            ]
            candidates.append(item)

    reason_counts: Counter[str] = Counter()
    for item in candidates:
        reason_counts.update(item["review_reasons"])

    # Group recurring ORG surfaces to make repeated annotation inconsistencies visible.
    org_surface_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mention in all_mentions:
        org_surface_groups[mention["normalized_surface"]].append(
            {
                "sentence_index": mention["sentence_index"],
                "surface": mention["surface"],
                "sentence": mention["sentence"],
                "start": mention["start"],
                "end": mention["end"],
            }
        )

    conflicting_org_surfaces = [
        {
            "surface": surface,
            "entity_types_seen": sorted(surface_types[surface]),
            "org_occurrences": len(occurrences),
            "examples": occurrences[:5],
        }
        for surface, occurrences in org_surface_groups.items()
        if len(surface_types[surface]) > 1
    ]
    conflicting_org_surfaces.sort(
        key=lambda item: (-item["org_occurrences"], item["surface"])
    )

    return {
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "split": "train",
        "existing_verified_corrections_applied": True,
        "org_mention_count": len(all_mentions),
        "review_candidate_count": len(candidates),
        "review_candidate_reason_counts": dict(reason_counts),
        "cross_type_org_surface_count": len(conflicting_org_surfaces),
        "cross_type_org_surfaces": conflicting_org_surfaces,
        "review_candidates": candidates,
        "all_org_mentions": all_mentions,
        "important_note": (
            "All review reasons are heuristic triage signals, not proof of "
            "incorrect labels. Do not apply corrections automatically. "
            "Review each candidate in its sentence context and record a "
            "human decision before changing the training labels."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a human-review queue for ORG annotations in WikiANN Vietnamese "
            "training data. No labels are modified."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "org_train_label_review.json",
    )
    args = parser.parse_args()

    dataset, label_names = load_wikiann(
        include_phoner_covid=False,
        apply_verified_corrections=True,
    )
    report = audit_org_train(dataset["train"], label_names)
    output = args.output.expanduser().resolve()
    write_results(output, report)

    print(f"Train sentences: {len(dataset['train'])}")
    print(f"ORG mentions: {report['org_mention_count']}")
    print(f"Review candidates: {report['review_candidate_count']}")
    print("Candidate reasons:")
    for reason, count in sorted(
        report["review_candidate_reason_counts"].items()
    ):
        print(f"  {reason}: {count}")
    print(f"Cross-type ORG surfaces: {report['cross_type_org_surface_count']}")
    print("No labels were changed.")
    print("Saved ORG review report:", output)


if __name__ == "__main__":
    main()
