# Cross-cell-line mean predictor

Run from the repository root with PyTorch, pandas and NumPy. No ONNX runtime,
training data or server access is required for prediction.

```bash
python3 scripts/inference/cross_cell_line/predict_mean.py \
  --context K562 --conditions HSPA9 AAMP --output transfer_means.npz
```

The output rows follow the requested conditions. Columns follow the 3,352
gene names in `genes`. The archive contains `conditions`, `context`, the
ensemble effect `delta`, `target_mean` (context control mean plus delta)
and `mixing` (0.75). Contexts are K562, RPE1, HepG2 and Jurkat. This is not
the 5,000-gene within-K562 task. The bundled control means are fixed; do
not use these as controls for a different cohort.

The transfer runner does not apply this shift automatically. For one raw
diffusion population X (cells by genes), match its context, condition and
gene order to row i, then apply exactly once:

```python
from scplad_transport.mean_correction import apply_mean_correction  # PYTHONPATH=src
corrected = apply_mean_correction(X, result["target_mean"][i], float(result["mixing"]))
```

## Provenance and independent check

The [PyTorch inference bundle](../checkpoints/cross_cell_line/mean_predictor_go_reactome_ensemble.pt)
is reconstructed from the public Response Lab ONNX export, not from the
original training files. SHA-256 of this distributed PT file:
`e255e17dbedac8087b855661e520697107cb333557585a007c50700fac0a3163`.
It retains three members (20261015, 20261016, 20261017), their source
checkpoint identifiers and hashes as reported by the browser manifest,
per-member prior normalization, shared scales, four control means and gene
order. These are mean-model seeds, not diffusion seeds. Only the 512 named
GO and Reactome inputs actually gathered by the graph are needed at runtime.

For verification, install onnx and onnxruntime in addition to the inference
dependencies. Download the four public files into an empty directory:

```bash
mkdir -p browser-reference
for name in manifest.json mean-predictor.onnx priors.f32 control-means.f32; do
  curl -fsSL "https://scplad.net/browser-model/$name" -o "browser-reference/$name"
done
python3 scripts/inference/cross_cell_line/export_transfer_bundle.py browser-reference --verify-only
```

The converter checks the pinned manifest and asset hashes, matches the full
2,336-feature browser matrix to the public CSV without DepMap columns, and
compares PyTorch and ONNX Runtime CPU deltas for all 2,164 targets per context.
The maximum absolute error observed across all four contexts was 5.96e-7
(acceptance limit 1e-5). This checks export equivalence, not retraining or
diffusion performance. A changed web release will fail the hash check.
To rebuild separately, replace `--verify-only` with `--output rebuilt.pt`.
