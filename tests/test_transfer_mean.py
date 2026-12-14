"""Check the standalone CLI against two single-row ONNX reference outputs."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class TransferMeanTests(unittest.TestCase):
    def test_public_bundle(self):
        script = Path(__file__).resolve().parents[1] / "scripts/inference/cross_cell_line/predict_mean.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "means.npz"
            subprocess.run([sys.executable, str(script), "--context", "K562",
                            "--conditions", "HSPA9", "AAMP+ctrl", "--output", str(path)],
                           cwd=tmp, check=True)
            with np.load(path, allow_pickle=False) as result:
                self.assertEqual(result["delta"].shape, (2, 3352))
                self.assertEqual(float(result["mixing"]), 0.75)
                self.assertEqual(result["conditions"].tolist(), ["HSPA9", "AAMP+ctrl"])
                self.assertEqual(result["genes"][:3].tolist(), ["MFSD3", "CYHR1", "KIF9"])
                np.testing.assert_allclose(result["delta"][:, :3],
                    [[0.00510325, 0.01961837, -0.01877379],
                     [0.00280055, 0.00445982, -0.00532586]], atol=1e-6, rtol=0)
                controls = result["target_mean"] - result["delta"]
                np.testing.assert_allclose(controls[0], controls[1], atol=1e-6)
