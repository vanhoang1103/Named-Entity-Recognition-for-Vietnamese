from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import sklearn_crfsuite
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from .common import (
    ROOT,
    entity_metrics,
    ids_to_labels,
    load_wikiann,
    verified_wikiann_train_correction_count,
    write_results,
)


def token_features(tokens: list[str], index: int) -> dict[str, object]:
    token = tokens[index]
    features: dict[str, object] = {
        "bias": 1.0,
        "word.lower": token.lower(),
        "word[-3:]": token[-3:],
        "word[-2:]": token[-2:],
        "word.isupper": token.isupper(),
        "word.istitle": token.istitle(),
        "word.isdigit": token.isdigit(),
        "word.length": len(token),
    }
    if index == 0:
        features["BOS"] = True
    else:
        previous = tokens[index - 1]
        features.update(
            {
                "-1:word.lower": previous.lower(),
                "-1:word.istitle": previous.istitle(),
            }
        )
    if index == len(tokens) - 1:
        features["EOS"] = True
    else:
        following = tokens[index + 1]
        features.update(
            {
                "+1:word.lower": following.lower(),
                "+1:word.istitle": following.istitle(),
            }
        )
    return features


def sentence_features(tokens: list[str]) -> list[dict[str, object]]:
    return [token_features(tokens, index) for index in range(len(tokens))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CRF WikiANN baseline.")
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "crf.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "crf_validation.json",
    )
    parser.add_argument(
        "--include-phoner-covid",
        action="store_true",
        help="Add PhoNER_COVID19 train data, projected to PER/ORG/LOC.",
    )
    parser.add_argument(
        "--apply-verified-corrections",
        action="store_true",
        help="Apply reviewed WikiANN train corrections; validation/test stay unchanged.",
    )
    args = parser.parse_args()

    dataset, label_names = load_wikiann(
        include_phoner_covid=args.include_phoner_covid,
        apply_verified_corrections=args.apply_verified_corrections,
    )
    train, validation = dataset["train"], dataset["validation"]
    x_train = [sentence_features(row["tokens"]) for row in train]
    y_train = [ids_to_labels(row["ner_tags"], label_names) for row in train]
    x_validation = [sentence_features(row["tokens"]) for row in validation]
    y_validation = [ids_to_labels(row["ner_tags"], label_names) for row in validation]

    model = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=args.max_iterations,
        all_possible_transitions=True,
    )
    model.fit(x_train, y_train)

    validation_predictions = [
        list(sequence) for sequence in model.predict(x_validation)
    ]
    validation_metrics = entity_metrics(y_validation, validation_predictions)

    model_path = args.model_path.expanduser().resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "labels": label_names,
            "include_phoner_covid": args.include_phoner_covid,
            "apply_verified_corrections": args.apply_verified_corrections,
            "verified_train_correction_count": (
                verified_wikiann_train_correction_count()
                if args.apply_verified_corrections
                else 0
            ),
        },
        model_path,
    )
    per_entity_report = classification_report(
        y_validation,
        validation_predictions,
        digits=4,
        zero_division=0,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
    )
    result_path = args.output.expanduser().resolve()
    results = {
        "model": "CRF",
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "seed": args.seed,
        "training_data_sources": (
            ["WikiANN vi train", "PhoNER_COVID19 train (PER/ORG/LOC projection)"]
            if args.include_phoner_covid
            else ["WikiANN vi train"]
        ),
        "validation": validation_metrics,
        "validation_entity_report": per_entity_report,
        "train_sentences": len(train),
        "validation_sentences": len(validation),
        "selection_metric": "strict entity-level F1",
        "verified_train_corrections": (
            verified_wikiann_train_correction_count()
            if args.apply_verified_corrections
            else 0
        ),
    }
    write_results(result_path, results)
    sequences_path = result_path.with_name(
        f"{result_path.stem}_sequences{result_path.suffix}"
    )
    sequences_path.parent.mkdir(parents=True, exist_ok=True)
    sequences_path.write_text(
        json.dumps(
            {"true": y_validation, "predicted": validation_predictions},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Validation:", validation_metrics)
    print("Test set was not evaluated; use: python -m src.evaluate_crf")
    print("Saved model:", model_path)
    print("Saved results:", result_path)


if __name__ == "__main__":
    main()
