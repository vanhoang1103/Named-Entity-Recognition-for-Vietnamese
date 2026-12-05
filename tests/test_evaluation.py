import unittest
from types import SimpleNamespace

import torch

from src.evaluation import evaluate_token_classifier
from src.decoding import is_valid_iob2_sequence


class FixedLogitsModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def eval(self) -> None:
        pass

    def __call__(self, **_: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.logits)


class EvaluationTests(unittest.TestCase):
    def test_padding_and_special_tokens_are_excluded_before_decoding(self) -> None:
        labels = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        logits = torch.full((1, 5, len(labels)), -5.0)
        logits[0, 0, labels.index("I-ORG")] = 10.0
        logits[0, 1, labels.index("B-PER")] = 10.0
        logits[0, 2, labels.index("I-PER")] = 10.0
        logits[0, 3, labels.index("I-ORG")] = 10.0
        logits[0, 4, labels.index("I-ORG")] = 10.0
        batch = {
            "input_ids": torch.zeros((1, 5), dtype=torch.long),
            "labels": torch.tensor([[-100, 1, 2, -100, -100]]),
        }

        result = evaluate_token_classifier(
            model=FixedLogitsModel(logits),
            loader=[batch],
            device=torch.device("cpu"),
            label_names=labels,
            use_cuda_amp=False,
        )

        self.assertEqual(result["true_sequences"], [["B-PER", "I-PER"]])
        self.assertEqual(
            result["constrained_predictions"], [["B-PER", "I-PER"]]
        )
        self.assertTrue(
            all(
                is_valid_iob2_sequence(sequence)
                for sequence in result["constrained_predictions"]
            )
        )


if __name__ == "__main__":
    unittest.main()
