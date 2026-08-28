import json
import tempfile
import unittest
from pathlib import Path

from axiom_runner import atomic_merge_result


class AtomicResultTests(unittest.TestCase):
    def test_merges_rows_and_replaces_matching_matrix_cell(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            environment = {"python": "test"}
            artifact = {"variant": "erm", "seed": 42, "path": "first.pt"}
            row = {"variant": "erm", "seed": 42, "test_accuracy": 0.5}
            atomic_merge_result(output, row, artifact, environment)
            atomic_merge_result(
                output,
                {"variant": "mixup-alpha-1", "seed": 42, "test_accuracy": 0.6},
                {"variant": "mixup-alpha-1", "seed": 42, "path": "second.pt"},
                environment,
            )
            atomic_merge_result(
                output,
                {"variant": "erm", "seed": 42, "test_accuracy": 0.7},
                {"variant": "erm", "seed": 42, "path": "replacement.pt"},
                environment,
            )
            payload = json.loads(output.read_text())
            self.assertEqual(payload["schema"], "result.json-v1")
            self.assertEqual(len(payload["results"]), 2)
            self.assertEqual(len(payload["artifacts"]), 2)
            self.assertEqual(payload["results"][-1]["test_accuracy"], 0.7)
            self.assertEqual(payload["artifacts"][-1]["path"], "replacement.pt")
            self.assertEqual(payload["environment"], environment)


if __name__ == "__main__":
    unittest.main()
