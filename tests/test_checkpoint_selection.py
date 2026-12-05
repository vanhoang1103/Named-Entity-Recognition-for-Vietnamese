import tempfile
import unittest
from pathlib import Path

from src.train_transformer import latest_compatible_checkpoint


class CheckpointSelectionTests(unittest.TestCase):
    def test_selects_highest_step_across_matching_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            older_run = root / "run-config123456-20261110-190000"
            newer_run = root / "run-config123456-20261110-220000"
            unrelated_run = root / "run-other123456-20261110-230000"
            older_run.mkdir()
            newer_run.mkdir()
            unrelated_run.mkdir()
            old_checkpoint = older_run / "checkpoint-00009480.pt"
            new_checkpoint = newer_run / "checkpoint-00000030.pt"
            unrelated_checkpoint = unrelated_run / "checkpoint-00099999.pt"
            old_checkpoint.touch()
            new_checkpoint.touch()
            unrelated_checkpoint.touch()

            selected = latest_compatible_checkpoint(root, {"config123456"})

            self.assertEqual(selected, old_checkpoint)

    def test_returns_none_when_no_compatible_checkpoint_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.assertIsNone(
                latest_compatible_checkpoint(
                    Path(temporary_directory), {"missing-config"}
                )
            )


if __name__ == "__main__":
    unittest.main()
