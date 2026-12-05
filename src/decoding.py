from __future__ import annotations

import numpy as np


def bio_constrained_decode(
    emissions: np.ndarray | list[list[float]], labels: list[str]
) -> list[str]:
    """Decode token emissions using only valid IOB2 start and transition rules."""
    scores = np.asarray(emissions, dtype=np.float64)
    if scores.ndim == 1 and scores.size == 0:
        return []
    if scores.ndim != 2 or scores.shape[1] != len(labels):
        raise ValueError(
            "Emissions must have shape (sequence_length, number_of_labels)."
        )
    if scores.shape[0] == 0:
        return []
    if not np.isfinite(scores).all():
        raise ValueError("Emission scores must all be finite.")

    parsed_labels: list[tuple[str, str | None]] = []
    for label in labels:
        if label == "O":
            parsed_labels.append(("O", None))
            continue
        prefix, separator, entity_type = label.partition("-")
        if not separator or prefix not in {"B", "I"} or not entity_type:
            raise ValueError(f"Unsupported IOB2 label: {label!r}")
        parsed_labels.append((prefix, entity_type))
    if "O" not in labels:
        raise ValueError("IOB2 label set must include the outside label 'O'.")

    label_count = len(labels)
    transitions = np.full((label_count, label_count), -np.inf)
    start_scores = np.full(label_count, -np.inf)
    for current, (prefix, entity_type) in enumerate(parsed_labels):
        if prefix in {"O", "B"}:
            start_scores[current] = 0.0
        for previous, (previous_prefix, previous_type) in enumerate(parsed_labels):
            if prefix in {"O", "B"} or (
                prefix == "I"
                and previous_type == entity_type
                and previous_prefix in {"B", "I"}
            ):
                transitions[previous, current] = 0.0

    dynamic_scores = start_scores + scores[0]
    backpointers = np.empty((scores.shape[0], label_count), dtype=np.int64)
    backpointers[0] = -1
    for position in range(1, scores.shape[0]):
        candidates = dynamic_scores[:, None] + transitions
        backpointers[position] = np.argmax(candidates, axis=0)
        dynamic_scores = (
            candidates[backpointers[position], np.arange(label_count)]
            + scores[position]
        )

    current = int(np.argmax(dynamic_scores))
    decoded_ids = [current]
    for position in range(scores.shape[0] - 1, 0, -1):
        current = int(backpointers[position, current])
        decoded_ids.append(current)
    decoded_ids.reverse()
    return [labels[index] for index in decoded_ids]


def is_valid_iob2_sequence(tags: list[str]) -> bool:
    active_type: str | None = None
    for tag in tags:
        if tag == "O":
            active_type = None
            continue
        prefix, separator, entity_type = tag.partition("-")
        if not separator or not entity_type or prefix not in {"B", "I"}:
            return False
        if prefix == "B":
            active_type = entity_type
        elif active_type != entity_type:
            return False
    return True
