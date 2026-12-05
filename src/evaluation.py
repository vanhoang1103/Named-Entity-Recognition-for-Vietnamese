from __future__ import annotations

from typing import Any

import numpy as np
import torch
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from torch.utils.data import DataLoader

from .common import entity_metrics, ids_to_labels
from .decoding import bio_constrained_decode


def evaluate_token_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_names: list[str],
    use_cuda_amp: bool,
) -> dict[str, Any]:
    model.eval()
    true_sequences: list[list[str]] = []
    raw_predictions: list[list[str]] = []
    constrained_predictions: list[list[str]] = []

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_cuda_amp,
            ):
                logits = model(**batch).logits.float().cpu().numpy()
            gold = batch["labels"].cpu().numpy()
            for sentence_logits, gold_ids in zip(logits, gold):
                valid_positions = np.flatnonzero(gold_ids != -100)
                if valid_positions.size == 0:
                    continue
                emissions = sentence_logits[valid_positions]
                true_ids = [int(gold_ids[position]) for position in valid_positions]
                raw_ids = emissions.argmax(axis=-1).tolist()
                true_sequences.append(ids_to_labels(true_ids, label_names))
                raw_predictions.append(ids_to_labels(raw_ids, label_names))
                constrained_predictions.append(
                    bio_constrained_decode(emissions, label_names)
                )

    return {
        "raw_argmax": entity_metrics(true_sequences, raw_predictions),
        "bio_constrained": entity_metrics(true_sequences, constrained_predictions),
        "true_sequences": true_sequences,
        "raw_predictions": raw_predictions,
        "constrained_predictions": constrained_predictions,
        "constrained_report": classification_report(
            true_sequences,
            constrained_predictions,
            digits=4,
            zero_division=0,
            mode="strict",
            scheme=IOB2,
            output_dict=True,
        ),
    }
