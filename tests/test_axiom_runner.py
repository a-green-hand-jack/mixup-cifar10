import json
import tempfile
import unittest
from pathlib import Path

from axiom_runner import METRICS, merge_result


class ResultMergeTest(unittest.TestCase):
    def test_preserves_distinct_matrix_rows_and_required_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            for variant, seed in (("erm", 42), ("mixup-alpha-1", 42)):
                row = {"variant": variant, "seed": seed, **{metric: 0 for metric in METRICS}}
                merge_result(path, row, {"type": "checkpoint", "path": f"{variant}.pt"}, {"python": "test"})
            result = json.loads(path.read_text())
            self.assertEqual(result["transport"], "result.json-v1")
            self.assertEqual(len(result["results"]), 2)
            self.assertTrue(result["artifacts"])
            self.assertTrue(result["environment"])


if __name__ == "__main__":
    unittest.main()
