from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from .common import ROOT, entity_metrics, ids_to_labels, load_wikiann, write_results
from .train_crf import sentence_features


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the selected CRF model on WikiANN test once."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "crf.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "crf_final_test.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"CRF model does not exist: {model_path}")
    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        parser.error(
            f"Test report already exists: {output_path}. "
            "Use another --output path or --overwrite only if a repeat test is intentional."
        )

    payload = joblib.load(model_path)
    model = payload["model"]
    label_names = payload["labels"]
    dataset, _ = load_wikiann()
    test = dataset["test"]
    true_sequences = [
        ids_to_labels(row["ner_tags"], label_names) for row in test
    ]
    predicted_sequences = [
        list(sequence)
        for sequence in model.predict(
            [sentence_features(row["tokens"]) for row in test]
        )
    ]
    metrics = entity_metrics(true_sequences, predicted_sequences)
    report = classification_report(
        true_sequences,
        predicted_sequences,
        digits=4,
        zero_division=0,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
    )
    result = {
        "model": "CRF",
        "model_path": str(model_path),
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "split": "test",
        "training_data_sources": (
            ["WikiANN vi train", "PhoNER_COVID19 train (PER/ORG/LOC projection)"]
            if payload.get("include_phoner_covid")
            else ["WikiANN vi train"]
        ),
        "sentence_count": len(test),
        "entity_metrics": metrics,
        "entity_report": report,
    }
    write_results(output_path, result)
    print("Test metrics:", metrics)
    print("Per-entity report:", report)
    print("Saved final test report:", output_path)


if __name__ == "__main__":
    main()
