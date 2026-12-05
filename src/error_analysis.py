from __future__ import annotations

import random
from collections import Counter
from typing import Any


Entity = tuple[int, int, str]


def extract_entities(tags: list[str]) -> list[Entity]:
    entities: list[Entity] = []
    start: int | None = None
    active_type: str | None = None

    for index in range(len(tags) + 1):
        tag = tags[index] if index < len(tags) else "O"
        prefix, separator, entity_type = tag.partition("-")
        continues = (
            separator
            and prefix == "I"
            and start is not None
            and entity_type == active_type
        )
        begins = separator and prefix == "B"
        malformed_inside = (
            separator
            and prefix == "I"
            and not continues
        )

        if start is not None and not continues:
            entities.append((start, index, active_type or ""))
            start = None
            active_type = None
        if begins or malformed_inside:
            start = index
            active_type = entity_type

    return entities


def _overlap(left: Entity, right: Entity) -> int:
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def _entity_record(tokens: list[str], entity: Entity) -> dict[str, Any]:
    start, end, entity_type = entity
    return {
        "start": start,
        "end": end,
        "type": entity_type,
        "text": " ".join(tokens[start:end]),
    }


def classify_sentence_errors(
    tokens: list[str], gold_tags: list[str], predicted_tags: list[str]
) -> list[dict[str, Any]]:
    gold_entities = extract_entities(gold_tags)
    predicted_entities = extract_entities(predicted_tags)
    candidates: list[tuple[tuple[int, int, int], int, int]] = []

    for gold_index, gold in enumerate(gold_entities):
        for predicted_index, predicted in enumerate(predicted_entities):
            overlap = _overlap(gold, predicted)
            if not overlap:
                continue
            exact = gold[:2] == predicted[:2]
            same_type = gold[2] == predicted[2]
            priority = (
                0 if exact else 1 if same_type else 2,
                -overlap,
                gold_index,
            )
            candidates.append((priority, gold_index, predicted_index))

    candidates.sort()
    matched_gold: set[int] = set()
    matched_predicted: set[int] = set()
    errors: list[dict[str, Any]] = []

    for _, gold_index, predicted_index in candidates:
        if gold_index in matched_gold or predicted_index in matched_predicted:
            continue
        gold = gold_entities[gold_index]
        predicted = predicted_entities[predicted_index]
        matched_gold.add(gold_index)
        matched_predicted.add(predicted_index)

        if gold[:2] == predicted[:2] and gold[2] == predicted[2]:
            continue
        category = (
            "Classification Error"
            if gold[:2] == predicted[:2]
            else "Boundary Error"
        )
        errors.append(
            {
                "category": category,
                "boundary_mismatch": gold[:2] != predicted[:2],
                "type_mismatch": gold[2] != predicted[2],
                "gold": _entity_record(tokens, gold),
                "predicted": _entity_record(tokens, predicted),
            }
        )

    for gold_index, gold in enumerate(gold_entities):
        if gold_index not in matched_gold:
            errors.append(
                {
                    "category": "False Negative",
                    "gold": _entity_record(tokens, gold),
                    "predicted": None,
                }
            )
    for predicted_index, predicted in enumerate(predicted_entities):
        if predicted_index not in matched_predicted:
            errors.append(
                {
                    "category": "False Positive",
                    "gold": None,
                    "predicted": _entity_record(tokens, predicted),
                }
            )
    return errors


def build_error_report(
    rows: list[dict[str, Any]],
    gold_sequences: list[list[str]],
    predicted_sequences: list[list[str]],
    *,
    limit: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    if limit < 1:
        raise ValueError("limit must be positive.")
    if not (len(rows) == len(gold_sequences) == len(predicted_sequences)):
        raise ValueError("Rows and prediction sequences must have the same length.")

    errors: list[dict[str, Any]] = []
    for sentence_index, (row, gold, predicted) in enumerate(
        zip(rows, gold_sequences, predicted_sequences)
    ):
        sentence_tokens = row["tokens"][: len(gold)]
        for error in classify_sentence_errors(sentence_tokens, gold, predicted):
            errors.append(
                {
                    "sentence_index": sentence_index,
                    "sentence": " ".join(sentence_tokens),
                    **error,
                }
            )

    category_order = (
        "False Negative",
        "False Positive",
        "Boundary Error",
        "Classification Error",
    )
    by_category: dict[str, list[dict[str, Any]]] = {
        category: [] for category in category_order
    }
    for error in errors:
        by_category[error["category"]].append(error)

    rng = random.Random(seed)
    for category_errors in by_category.values():
        rng.shuffle(category_errors)
    selected: list[dict[str, Any]] = []
    while len(selected) < min(limit, len(errors)):
        added = False
        for category in category_order:
            if by_category[category] and len(selected) < limit:
                selected.append(by_category[category].pop())
                added = True
        if not added:
            break

    return {
        "total_error_count": len(errors),
        "selected_error_count": len(selected),
        "error_counts": dict(Counter(error["category"] for error in errors)),
        "sampling": {
            "method": "deterministic round-robin across error categories",
            "seed": seed,
            "limit": limit,
        },
        "examples": selected,
    }
