import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import axiom_runner


class RunnerTests(unittest.TestCase):
    def test_mixup_disabled_is_identity(self):
        inputs = torch.randn(3, 2)
        targets = torch.tensor([0, 1, 2])
        mixed, first, second, coefficient = axiom_runner.mixup(inputs, targets, 0)
        self.assertTrue(torch.equal(mixed, inputs))
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(coefficient, 1.0)

    def test_result_merges_variants_and_preserves_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "out.json"
            artifact = Path(directory) / "checkpoint.pt"
            artifact.write_bytes(b"checkpoint")
            with mock.patch.dict(os.environ, {"AXIOM_RESULT_PATH": str(result)}):
                axiom_runner.atomic_merge_result({"variant": "erm", "test_accuracy": 0}, artifact)
                axiom_runner.atomic_merge_result({"variant": "mixup-alpha-1", "test_accuracy": 0}, artifact)
            payload = json.loads(result.read_text())
            self.assertEqual(payload["transport"], "result.json-v1")
            self.assertEqual([row["variant"] for row in payload["results"]], ["erm", "mixup-alpha-1"])
            self.assertTrue(payload["artifacts"])
            self.assertTrue(payload["environment"])


if __name__ == "__main__":
    unittest.main()
