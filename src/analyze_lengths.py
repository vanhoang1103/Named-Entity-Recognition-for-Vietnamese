from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .common import DEFAULT_MODEL, ROOT, load_wikiann, write_results
from .error_analysis import extract_entities


def profile_split(
    rows: Any, tokenizer: Any, max_lengths: list[int], batch_size: int
) -> dict[str, Any]:
    profiles = {
        max_length: {
            "truncated_sentence_count": 0,
            "truncated_entity_count": 0,
            "partially_truncated_entity_count": 0,
            "sentence_indexes_with_truncation": [],
        }
        for max_length in max_lengths
    }
    tokenized_lengths: list[int] = []

    for batch_start in range(0, len(rows), batch_size):
        batch_end = min(batch_start + batch_size, len(rows))
        batch_rows = rows[batch_start:batch_end]
        if isinstance(batch_rows, dict):
            batch_tokens = batch_rows["tokens"]
            batch_labels = batch_rows["ner_labels"]
        else:
            batch_tokens = [row["tokens"] for row in batch_rows]
            batch_labels = [row["ner_labels"] for row in batch_rows]
        encoded = tokenizer(
            batch_tokens,
            is_split_into_words=True,
            truncation=False,
        )
        for offset in range(len(batch_tokens)):
            sentence_index = batch_start + offset
            input_length = len(encoded["input_ids"][offset])
            tokenized_lengths.append(input_length)
            word_ids = encoded.word_ids(batch_index=offset)
            entities = extract_entities(batch_labels[offset])

            for max_length in max_lengths:
                if input_length <= max_length:
                    continue
                profile = profiles[max_length]
                profile["truncated_sentence_count"] += 1
                if len(profile["sentence_indexes_with_truncation"]) < 100:
                    profile["sentence_indexes_with_truncation"].append(sentence_index)
                retained_word_ids = {
                    word_id
                    for word_id in word_ids[:max_length]
                    if word_id is not None
                }
                for start, end, _ in entities:
                    entity_word_ids = set(range(start, end))
                    missing_words = entity_word_ids - retained_word_ids
                    if missing_words:
                        profile["truncated_entity_count"] += 1
                        if retained_word_ids.intersection(entity_word_ids):
                            profile["partially_truncated_entity_count"] += 1

    sorted_lengths = sorted(tokenized_lengths)
    if not sorted_lengths:
        raise RuntimeError("Cannot profile an empty dataset split.")
    for max_length, profile in profiles.items():
        profile["truncated_sentence_rate"] = (
            profile["truncated_sentence_count"] / len(rows)
        )
        profile["max_length"] = max_length
    return {
        "sentence_count": len(rows),
        "tokenizer_length_includes_special_tokens": True,
        "tokenized_length": {
            "min": sorted_lengths[0],
            "median": sorted_lengths[len(sorted_lengths) // 2],
            "p90": sorted_lengths[int((len(sorted_lengths) - 1) * 0.9)],
            "p95": sorted_lengths[int((len(sorted_lengths) - 1) * 0.95)],
            "max": sorted_lengths[-1],
        },
        "max_length_profiles": list(profiles.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure truncation and entity loss at chosen sequence lengths."
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "xlmr_lora")
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--max-lengths", type=int, nargs="+", default=[128, 192, 256])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "validation_length_profile.json",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or any(length < 8 for length in args.max_lengths):
        parser.error("batch-size must be positive and each max-length must be at least 8.")

    model_dir = args.model_dir.expanduser().resolve()
    tokenizer_source = model_dir if (model_dir / "tokenizer.json").is_file() else DEFAULT_MODEL
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for word-id alignment.")
    dataset, label_names = load_wikiann()
    rows = dataset[args.split]
    rows = rows.add_column(
        "ner_labels",
        [
            [label_names[int(tag_id)] for tag_id in tags]
            for tags in rows["ner_tags"]
        ],
    )
    report = {
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "split": args.split,
        "tokenizer": str(tokenizer_source),
        "test_split_used_for_analysis": False,
        "profile": profile_split(rows, tokenizer, args.max_lengths, args.batch_size),
    }
    output = args.output.expanduser().resolve()
    write_results(output, report)
    print("Length profile:", report["profile"]["tokenized_length"])
    for item in report["profile"]["max_length_profiles"]:
        print(
            f"max_length={item['max_length']}: "
            f"truncated sentences={item['truncated_sentence_count']}, "
            f"entities={item['truncated_entity_count']}, "
            f"partially truncated entities={item['partially_truncated_entity_count']}"
        )
    print("Saved length profile:", output)


if __name__ == "__main__":
    main()
