import unittest

from src.analyze_lengths import profile_split
from src.audit_dataset import audit_split, is_numeric_only_surface


class EncodedBatch(dict):
    def __init__(self, input_ids, batch_word_ids):
        super().__init__(input_ids=input_ids)
        self.batch_word_ids = batch_word_ids

    def word_ids(self, batch_index):
        return self.batch_word_ids[batch_index]


class ThreeWordTokenizer:
    def __call__(self, tokens, **_):
        return EncodedBatch(
            input_ids=[[0, 10, 11, 12, 2] for _ in tokens],
            batch_word_ids=[[None, 0, 1, 2, None] for _ in tokens],
        )


class DataAuditTests(unittest.TestCase):
    def test_numeric_only_candidate_requires_digit_and_no_letters(self) -> None:
        self.assertTrue(is_numeric_only_surface("2002 - 2004"))
        self.assertTrue(is_numeric_only_surface("12,5%"))
        self.assertFalse(is_numeric_only_surface("7-Eleven"))
        self.assertFalse(is_numeric_only_surface("Bách khoa"))

    def test_audit_counts_entities_invalid_bio_and_type_conflicts(self) -> None:
        rows = [
            {"tokens": ["Đại", "học"], "ner_tags": [3, 4]},
            {"tokens": ["Đại", "học"], "ner_tags": [5, 6]},
            {"tokens": ["Sai"], "ner_tags": [2]},
        ]

        report = audit_split(
            rows,
            ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
        )

        self.assertEqual(report["invalid_iob2_sentence_count"], 1)
        self.assertEqual(report["multi_token_entity_count_by_type"], {"ORG": 1, "LOC": 1})
        self.assertEqual(report["surfaces_with_multiple_entity_types_count"], 1)
        self.assertEqual(
            report["surface_type_conflict_examples"][0]["surface"], "đại học"
        )
        self.assertEqual(len(report["multi_token_entity_examples"]), 2)

    def test_length_profile_detects_entity_clipped_by_tokenizer_limit(self) -> None:
        rows = [
            {
                "tokens": ["A", "B", "C"],
                "ner_tags": [0, 3, 4],
                "ner_labels": ["O", "B-ORG", "I-ORG"],
            }
        ]

        report = profile_split(rows, ThreeWordTokenizer(), [3, 4, 8], batch_size=1)
        by_length = {
            entry["max_length"]: entry
            for entry in report["max_length_profiles"]
        }

        self.assertEqual(by_length[3]["truncated_entity_count"], 1)
        self.assertEqual(by_length[3]["partially_truncated_entity_count"], 1)
        self.assertEqual(by_length[4]["truncated_entity_count"], 0)
        self.assertEqual(by_length[8]["truncated_sentence_count"], 0)


if __name__ == "__main__":
    unittest.main()
