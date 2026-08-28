import json
import os
import tempfile
import unittest
from pathlib import Path

import axiom_result


class ResultWriterTest(unittest.TestCase):
    def test_atomic_merge_preserves_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = Path(temporary) / "result.json"
            os.environ["AXIOM_RESULT_PATH"] = str(result)
            environment = {"device": "cpu"}
            metrics = {name: 0 for name in ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")}
            axiom_result.atomic_merge_result({"variant": "erm", "seed": 42, **metrics}, {"path": "a"}, environment)
            axiom_result.atomic_merge_result({"variant": "mixup-alpha-1", "seed": 42, **metrics}, {"path": "b"}, environment)
            payload = json.loads(result.read_text())
            self.assertEqual(payload["schema"], "result.json-v1")
            self.assertEqual(len(payload["results"]), 2)
            self.assertEqual(payload["artifacts"], [{"path": "a"}, {"path": "b"}])
            self.assertEqual(payload["environment"], environment)


if __name__ == "__main__":
    unittest.main()
