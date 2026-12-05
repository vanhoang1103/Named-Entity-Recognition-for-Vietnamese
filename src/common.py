from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "unimelb-nlp/wikiann"
DATASET_CONFIG = "vi"
DEFAULT_MODEL = "xlm-roberta-base"
PHONER_COVID_COMMIT = "9af190aa76adcfad0a2d14fab9bcab2b252c9c2e"
PHONER_COVID_TRAIN_URL = (
    "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/"
    f"{PHONER_COVID_COMMIT}/data/syllable/train_syllable.conll"
)


def _download_phoner_train() -> Path:
    data_path = ROOT / "data" / "phoner_covid19" / "train_syllable.conll"
    if data_path.is_file():
        return data_path

    data_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = data_path.with_suffix(".download")
    try:
        with urlopen(PHONER_COVID_TRAIN_URL, timeout=60) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"PhoNER_COVID19 download returned HTTP {response.status}."
                )
            content = response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Could not download the PhoNER_COVID19 training split. "
            f"Check Internet access or download it from {PHONER_COVID_TRAIN_URL} "
            f"to {data_path}."
        ) from exc

    if not content:
        raise RuntimeError("The downloaded PhoNER_COVID19 training file is empty.")
    temporary_path.write_bytes(content)
    temporary_path.replace(data_path)
    return data_path


def _load_phoner_training_data(label_names: list[str], features: Any) -> Dataset:
    required_labels = {
        "O",
        "B-PER",
        "I-PER",
        "B-ORG",
        "I-ORG",
        "B-LOC",
        "I-LOC",
    }
    if not required_labels.issubset(label_names):
        raise RuntimeError(
            "WikiANN labels do not contain the expected PER/ORG/LOC BIO labels: "
            f"{label_names}"
        )
    label_to_id = {label: index for index, label in enumerate(label_names)}
    entity_mapping = {
        "NAME": "PER",
        "ORGANIZATION": "ORG",
        "LOCATION": "LOC",
    }
    sentences: list[list[str]] = []
    tag_sequences: list[list[int]] = []
    tokens: list[str] = []
    tags: list[int] = []
    data_path = _download_phoner_train()

    for line_number, raw_line in enumerate(
        data_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            if tokens:
                sentences.append(tokens)
                tag_sequences.append(tags)
                tokens, tags = [], []
            continue
        columns = line.rsplit(maxsplit=1)
        if len(columns) != 2:
            raise RuntimeError(
                f"Invalid CoNLL row at {data_path}:{line_number}: {raw_line!r}"
            )
        token, source_tag = columns
        target_tag = "O"
        if source_tag != "O":
            prefix, separator, source_type = source_tag.partition("-")
            target_type = entity_mapping.get(source_type)
            if separator and prefix in {"B", "I"} and target_type:
                target_tag = f"{prefix}-{target_type}"
        if target_tag not in label_to_id:
            raise RuntimeError(
                f"Mapped PhoNER label {target_tag!r} is not in WikiANN labels."
            )
        tokens.append(token)
        tags.append(label_to_id[target_tag])

    if tokens:
        sentences.append(tokens)
        tag_sequences.append(tags)
    if not sentences:
        raise RuntimeError(f"No sentences were parsed from {data_path}.")

    phoner_dataset = Dataset.from_dict(
        {"tokens": sentences, "ner_tags": tag_sequences},
        features=features,
    )
    return phoner_dataset


def verified_wikiann_train_correction_manifest() -> dict[str, Any]:
    path = ROOT / "data" / "verified_wikiann_train_corrections.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("dataset") != DATASET_ID
        or manifest.get("config") != DATASET_CONFIG
        or manifest.get("split") != "train"
    ):
        raise RuntimeError(f"Unexpected correction manifest metadata in {path}.")
    return manifest


def verified_wikiann_train_correction_count() -> int:
    manifest = verified_wikiann_train_correction_manifest()
    return sum(len(entry["spans"]) for entry in manifest["corrections"])


def _apply_verified_wikiann_train_corrections(
    train: Dataset,
    label_names: list[str],
    manifest: dict[str, Any] | None = None,
) -> Dataset:
    if manifest is None:
        manifest = verified_wikiann_train_correction_manifest()
    label_to_id = {label: index for index, label in enumerate(label_names)}
    corrections_by_index: dict[int, list[dict[str, Any]]] = {}
    for entry in manifest["corrections"]:
        sentence_index = int(entry["sentence_index"])
        if sentence_index in corrections_by_index:
            raise RuntimeError(
                f"Duplicate correction row in manifest: {sentence_index}."
            )
        corrections_by_index[sentence_index] = entry["spans"]

    def correct_batch(
        batch: dict[str, list], indices: list[int]
    ) -> dict[str, list[list[int]]]:
        corrected_sequences = [list(tags) for tags in batch["ner_tags"]]
        for batch_index, sentence_index in enumerate(indices):
            corrected_tokens: set[int] = set()
            for correction in corrections_by_index.get(sentence_index, []):
                start = int(correction["start"])
                expected_tokens = correction["tokens"]
                if not expected_tokens:
                    raise RuntimeError(
                        f"Empty correction span at WikiANN train sentence "
                        f"{sentence_index}, span {start}."
                    )
                end = start + len(expected_tokens)
                if start < 0 or end > len(batch["tokens"][batch_index]):
                    raise RuntimeError(
                        "Verified correction span is out of bounds at WikiANN "
                        f"train sentence {sentence_index}, span {start}:{end}."
                    )
                if batch["tokens"][batch_index][start:end] != expected_tokens:
                    raise RuntimeError(
                        "Verified correction token mismatch at WikiANN train "
                        f"sentence {sentence_index}, span {start}:{end}."
                    )
                if corrected_tokens.intersection(range(start, end)):
                    raise RuntimeError(
                        "Overlapping correction spans at WikiANN train sentence "
                        f"{sentence_index}, span {start}:{end}."
                    )
                corrected_tokens.update(range(start, end))
                original_labels = correction.get("original_labels")
                replacement_labels = correction.get("replacement_labels")
                if original_labels is None and replacement_labels is None:
                    original_label = manifest.get("original_label")
                    replacement_label = manifest.get("replacement_label")
                    if original_label is None or replacement_label is None:
                        raise RuntimeError(
                            "Correction must define per-token labels or "
                            "manifest-level original_label/replacement_label."
                        )
                    original_labels = [original_label] * len(expected_tokens)
                    replacement_labels = [replacement_label] * len(expected_tokens)
                elif original_labels is None or replacement_labels is None:
                    raise RuntimeError(
                        "Correction must define both original_labels and "
                        "replacement_labels."
                    )
                if (
                    len(original_labels) != len(expected_tokens)
                    or len(replacement_labels) != len(expected_tokens)
                ):
                    raise RuntimeError(
                        "Correction token and label counts differ at WikiANN "
                        f"train sentence {sentence_index}, span {start}:{end}."
                    )
                unknown_labels = (
                    set(original_labels).union(replacement_labels)
                    .difference(label_to_id)
                )
                if unknown_labels:
                    raise RuntimeError(
                        "Correction manifest references unknown BIO labels: "
                        f"{sorted(unknown_labels)}."
                    )
                expected_ids = [
                    label_to_id[label] for label in original_labels
                ]
                if corrected_sequences[batch_index][start:end] != expected_ids:
                    raise RuntimeError(
                        "Verified correction label mismatch at WikiANN train "
                        f"sentence {sentence_index}, span {start}:{end}."
                    )
                corrected_sequences[batch_index][start:end] = [
                    label_to_id[label] for label in replacement_labels
                ]
        return {"ner_tags": corrected_sequences}

    return train.map(
        correct_batch,
        batched=True,
        with_indices=True,
        desc="Applying manually verified WikiANN train corrections",
    )


def load_wikiann(
    include_phoner_covid: bool = False,
    apply_verified_corrections: bool = False,
) -> tuple[DatasetDict, list[str]]:
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG)
    required = {"train", "validation", "test"}
    missing = required.difference(dataset.keys())
    if missing:
        raise RuntimeError(f"Dataset is missing required splits: {sorted(missing)}")
    feature = dataset["train"].features["ner_tags"].feature
    labels = list(feature.names)
    if not labels or "O" not in labels:
        raise RuntimeError(f"Unexpected WikiANN label set: {labels}")
    dataset = dataset.select_columns(["tokens", "ner_tags"])
    if apply_verified_corrections:
        dataset["train"] = _apply_verified_wikiann_train_corrections(
            dataset["train"], labels
        )
    if include_phoner_covid:
        phoner_train = _load_phoner_training_data(
            labels, dataset["train"].features
        )
        dataset["train"] = concatenate_datasets(
            [dataset["train"], phoner_train]
        ).shuffle(seed=42)
    return dataset, labels


def fix_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def entity_metrics(
    true_sequences: list[list[str]], pred_sequences: list[list[str]]
) -> dict[str, float]:
    return {
        "precision": float(
            precision_score(
                true_sequences,
                pred_sequences,
                mode="strict",
                scheme=IOB2,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                true_sequences,
                pred_sequences,
                mode="strict",
                scheme=IOB2,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                true_sequences,
                pred_sequences,
                mode="strict",
                scheme=IOB2,
                zero_division=0,
            )
        ),
    }


def write_results(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=json_serializable_default,
        )
        + "\n",
        encoding="utf-8",
    )


def json_serializable_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def ids_to_labels(ids: list[int], labels: list[str]) -> list[str]:
    return [labels[index] for index in ids]
