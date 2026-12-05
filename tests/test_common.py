import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from datasets import Dataset

from src.common import (
    _apply_verified_wikiann_train_corrections,
    verified_wikiann_train_correction_count,
    verified_wikiann_train_correction_manifest,
    write_results,
)


class ResultsSerializationTests(unittest.TestCase):
    def test_write_results_serializes_numpy_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "results.json"
            write_results(
                output_path,
                {
                    "support": np.int64(3),
                    "scores": np.array([0.5, 1.0]),
                },
            )

            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                {"support": 3, "scores": [0.5, 1.0]},
            )

    def test_verified_correction_manifest_has_explicit_exclusions(self) -> None:
        manifest = verified_wikiann_train_correction_manifest()

        self.assertEqual(verified_wikiann_train_correction_count(), 73)
        self.assertEqual(len(manifest["excluded_review_candidates"]), 3)
        self.assertEqual(manifest["original_label"], "B-ORG")
        self.assertEqual(manifest["replacement_label"], "O")

    def test_correction_manifest_supports_per_token_bio_labels(self) -> None:
        labels = ["O", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        train = Dataset.from_dict(
            {"tokens": [["Công", "ty"]], "ner_tags": [[1, 2]]}
        )
        manifest = {
            "corrections": [
                {
                    "sentence_index": 0,
                    "spans": [
                        {
                            "start": 0,
                            "tokens": ["Công", "ty"],
                            "original_labels": ["B-ORG", "I-ORG"],
                            "replacement_labels": ["B-LOC", "I-LOC"],
                        }
                    ],
                }
            ]
        }

        corrected = _apply_verified_wikiann_train_corrections(
            train, labels, manifest
        )

        self.assertEqual(corrected[0]["ner_tags"], [3, 4])

    def test_correction_manifest_preserves_legacy_global_labels(self) -> None:
        labels = ["O", "B-ORG", "I-ORG"]
        train = Dataset.from_dict({"tokens": [["1989"]], "ner_tags": [[1]]})
        manifest = {
            "original_label": "B-ORG",
            "replacement_label": "O",
            "corrections": [
                {
                    "sentence_index": 0,
                    "spans": [{"start": 0, "tokens": ["1989"]}],
                }
            ],
        }

        corrected = _apply_verified_wikiann_train_corrections(
            train, labels, manifest
        )

        self.assertEqual(corrected[0]["ner_tags"], [0])

    def test_correction_manifest_rejects_mismatched_original_token_label(self) -> None:
        labels = ["O", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        train = Dataset.from_dict(
            {"tokens": [["Công", "ty"]], "ner_tags": [[1, 2]]}
        )
        manifest = {
            "corrections": [
                {
                    "sentence_index": 0,
                    "spans": [
                        {
                            "start": 0,
                            "tokens": ["Công", "ty"],
                            "original_labels": ["B-ORG", "B-ORG"],
                            "replacement_labels": ["B-LOC", "I-LOC"],
                        }
                    ],
                }
            ]
        }

        with self.assertRaisesRegex(RuntimeError, "label mismatch"):
            _apply_verified_wikiann_train_corrections(
                train, labels, manifest
            )


if __name__ == "__main__":
    unittest.main()
