import unittest

from src.error_analysis import build_error_report, classify_sentence_errors


class ErrorAnalysisTests(unittest.TestCase):
    def test_classifies_false_negative_false_positive_and_boundary_error(self) -> None:
        tokens = ["Hà", "Nội", "đón", "Apple"]
        gold = ["B-LOC", "I-LOC", "O", "O"]
        predicted = ["B-LOC", "O", "B-ORG", "B-ORG"]

        errors = classify_sentence_errors(tokens, gold, predicted)

        self.assertEqual(
            {error["category"] for error in errors},
            {"Boundary Error", "False Positive"},
        )
        boundary = next(
            error for error in errors if error["category"] == "Boundary Error"
        )
        self.assertEqual(boundary["gold"]["text"], "Hà Nội")
        self.assertEqual(boundary["predicted"]["text"], "Hà")

    def test_classifies_exact_span_wrong_type(self) -> None:
        errors = classify_sentence_errors(
            ["Đại", "học", "Bách", "khoa"],
            ["B-ORG", "I-ORG", "I-ORG", "I-ORG"],
            ["B-LOC", "I-LOC", "I-LOC", "I-LOC"],
        )

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["category"], "Classification Error")
        self.assertFalse(errors[0]["boundary_mismatch"])
        self.assertTrue(errors[0]["type_mismatch"])

    def test_records_both_type_and_boundary_mismatch(self) -> None:
        errors = classify_sentence_errors(
            ["Đại", "học", "Bách", "khoa"],
            ["B-ORG", "I-ORG", "I-ORG", "I-ORG"],
            ["B-LOC", "I-LOC", "O", "O"],
        )

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["category"], "Boundary Error")
        self.assertTrue(errors[0]["boundary_mismatch"])
        self.assertTrue(errors[0]["type_mismatch"])

    def test_report_limits_examples_and_preserves_total_counts(self) -> None:
        rows = [{"tokens": ["An", "đến", "Hà", "Nội"]}] * 2
        gold = [["B-PER", "O", "B-LOC", "I-LOC"]] * 2
        predicted = [["O", "O", "B-LOC", "O"]] * 2

        report = build_error_report(rows, gold, predicted, limit=2, seed=7)

        self.assertEqual(report["total_error_count"], 4)
        self.assertEqual(report["selected_error_count"], 2)
        self.assertEqual(sum(report["error_counts"].values()), 4)


if __name__ == "__main__":
    unittest.main()
