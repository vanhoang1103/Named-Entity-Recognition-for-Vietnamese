import unittest

import numpy as np

from src.decoding import bio_constrained_decode, is_valid_iob2_sequence


class BioConstrainedDecodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]

    def test_decodes_illegal_initial_inside_tag_as_valid_path(self) -> None:
        emissions = np.full((3, len(self.labels)), -5.0)
        emissions[0, self.labels.index("I-PER")] = 10.0
        emissions[1, self.labels.index("I-PER")] = 10.0
        emissions[2, self.labels.index("O")] = 10.0

        decoded = bio_constrained_decode(emissions, self.labels)

        self.assertEqual(decoded, ["B-PER", "I-PER", "O"])
        self.assertTrue(is_valid_iob2_sequence(decoded))

    def test_does_not_allow_inside_tag_after_other_entity_type(self) -> None:
        emissions = np.full((2, len(self.labels)), -5.0)
        emissions[0, self.labels.index("B-PER")] = 10.0
        emissions[1, self.labels.index("I-ORG")] = 10.0

        decoded = bio_constrained_decode(emissions, self.labels)

        self.assertTrue(is_valid_iob2_sequence(decoded))
        self.assertNotEqual(decoded, ["B-PER", "I-ORG"])

    def test_excludes_non_first_subtokens_and_special_tokens_by_input_selection(self) -> None:
        all_logits = np.full((5, len(self.labels)), -10.0)
        all_logits[:, self.labels.index("I-LOC")] = 10.0
        word_positions = [1, 3]

        decoded = bio_constrained_decode(all_logits[word_positions], self.labels)

        self.assertEqual(decoded, ["B-LOC", "I-LOC"])

    def test_empty_sequence(self) -> None:
        self.assertEqual(bio_constrained_decode([], self.labels), [])


if __name__ == "__main__":
    unittest.main()
