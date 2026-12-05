from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
)

from .common import DEFAULT_MODEL, ROOT, load_wikiann, write_results
from .error_analysis import build_error_report
from .evaluation import evaluate_token_classifier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the selected XLM-R LoRA model on WikiANN test once."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models" / "xlmr_lora",
        help="Selected adapter directory or a candidate adapter directory.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Save a stratified sample of entity-level errors (Validation only).",
    )
    parser.add_argument(
        "--error-limit",
        type=int,
        default=200,
        help="Maximum number of error examples to include.",
    )
    parser.add_argument(
        "--error-output",
        type=Path,
        default=ROOT / "results" / "xlmr_validation_errors.json",
        help="Output path for the optional error analysis report.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Defaults to the selected adapter's training setting, or 128 if absent.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Use validation for experiments; reserve test for final evaluation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing test report.",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.error_limit < 1 or (
        args.max_length is not None and args.max_length < 8
    ):
        parser.error(
            "batch-size and error-limit must be positive, and max-length must be at least 8."
        )
    if args.error_analysis and args.split != "validation":
        parser.error("Error analysis is restricted to Validation; Test remains held out.")

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        parser.error(f"Adapter directory does not exist: {model_dir}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else ROOT
        / "results"
        / (
            "xlmr_final_test.json"
            if args.split == "test"
            else "xlmr_validation_decode.json"
        )
    )
    if output_path.exists() and not args.overwrite:
        parser.error(
            f"Test report already exists: {output_path}. "
            "Use another --output path or --overwrite only if a repeat test is intentional."
        )
    base_model_path = model_dir / "base_model.json"
    base_model_name = (
        json.loads(base_model_path.read_text(encoding="utf-8"))["model"]
        if base_model_path.is_file()
        else DEFAULT_MODEL
    )
    training_config_path = model_dir / "training_config.json"
    training_config = (
        json.loads(training_config_path.read_text(encoding="utf-8"))
        if training_config_path.is_file()
        else {}
    )
    max_length = args.max_length or int(training_config.get("max_length", 128))

    dataset, label_names = load_wikiann()
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {index: label for index, label in enumerate(label_names)}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for word_ids label alignment.")

    def tokenize_batch(batch: dict[str, list]) -> dict[str, list]:
        encoded = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )
        aligned_labels = []
        for batch_index, tags in enumerate(batch["ner_tags"]):
            word_ids = encoded.word_ids(batch_index=batch_index)
            previous_word_id = None
            sequence_labels = []
            for word_id in word_ids:
                if word_id is None:
                    sequence_labels.append(-100)
                elif word_id != previous_word_id:
                    sequence_labels.append(tags[word_id])
                else:
                    sequence_labels.append(-100)
                previous_word_id = word_id
            aligned_labels.append(sequence_labels)
        encoded["labels"] = aligned_labels
        return encoded

    eval_data = dataset[args.split].map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset[args.split].column_names,
        desc=f"Preparing WikiANN {args.split} split",
    )
    loader = DataLoader(
        eval_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=DataCollatorForTokenClassification(tokenizer=tokenizer),
    )
    if training_config.get("fine_tuning", "lora").lower() == "full":
        model = AutoModelForTokenClassification.from_pretrained(model_dir)
    else:
        base_model = AutoModelForTokenClassification.from_pretrained(
            base_model_name,
            num_labels=len(label_names),
            id2label=id_to_label,
            label2id=label_to_id,
        )
        model = PeftModel.from_pretrained(base_model, model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.to(device)

    result = evaluate_token_classifier(
        model=model,
        loader=loader,
        device=device,
        label_names=label_names,
        use_cuda_amp=device.type == "cuda",
    )
    payload = {
        "model": base_model_name,
        "adapter_path": str(model_dir),
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "split": args.split,
        "training_data_sources": (
            ["WikiANN vi train", "PhoNER_COVID19 train (PER/ORG/LOC projection)"]
            if training_config.get("include_phoner_covid")
            else ["WikiANN vi train"]
        ),
        "sentence_count": len(dataset[args.split]),
        "device": str(device),
        "batch_size": args.batch_size,
        "max_length": max_length,
        "training_config": training_config,
        "raw_argmax": result["raw_argmax"],
        "bio_constrained": result["bio_constrained"],
        "entity_report_bio_constrained": result["constrained_report"],
        "decoder": "iob2-viterbi-v1",
    }
    write_results(output_path, payload)
    print("Raw argmax:", result["raw_argmax"])
    print("BIO-constrained:", result["bio_constrained"])
    print("Per-entity report:", result["constrained_report"])
    print(f"Saved {args.split} report:", output_path)
    if args.error_analysis:
        error_report = build_error_report(
            dataset[args.split],
            result["true_sequences"],
            result["constrained_predictions"],
            limit=args.error_limit,
        )
        error_report.update(
            {
                "model": base_model_name,
                "adapter_path": str(model_dir),
                "dataset": "unimelb-nlp/wikiann",
                "split": "validation",
                "decoder": "iob2-viterbi-v1",
                "max_length": max_length,
            }
        )
        error_output = args.error_output.expanduser().resolve()
        write_results(error_output, error_report)
        print("Validation error counts:", error_report["error_counts"])
        print(
            f"Saved {error_report['selected_error_count']} error examples: "
            f"{error_output}"
        )


if __name__ == "__main__":
    main()
