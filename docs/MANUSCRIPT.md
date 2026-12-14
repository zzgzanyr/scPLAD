# Current English manuscript: six main figures

[Numerical tables and dictionary](../figure_reproduction/source_data/current_manuscript/README.md)
are distinct from the July five-figure archive. The old Fig. 5 is an HSPA9
case study, not the present Fig. 5. The archive runner and notebooks do not
rebuild the current six figures. From the repository root run
`python3 bin/check_manuscript.py` to check the released summaries, not to
recompute metrics from individual cells.

| Figure | Source or scope |
| --- | --- |
| 1-2 | Framework and metric illustrations. The historical artwork is not a current panel registry. |
| 3 | K562 benchmark, gene order and prior ablation CSVs. Reported comparisons use three diffusion seeds. |
| 4a-d | Cross-cell K562, 1,086 conditions. See the complete numeric record, coverage diagnostics and seed stability tables. |
| 4e, S5e-h | Interaction-context diagnostic: three diffusion seeds **before** mean correction. |
| S5a-d | Coverage zero, 506 conditions: three-seed means and sample SD. Open diamonds are a separate source-validation-selected run (20260601), not the headline estimates. |
| 5a-b, S6 | Complete scPLAD uses three seeds. Fixed-mean comparisons recenter both methods to the same mean, using one diffusion seed (K562: 20260613; transfer: 20260601). See the empirical residual table. |
| 5c | Label permutations use three seeds. The 14 tables do not include the full permutation outputs. |
| 5d, S7 | K562 diffusion seed 20260613, fixed 0.75 correction. Error bars are over five matched control draws at each size, not model seeds. The full pool is a single reference. |
| 6 | HSPA9: average effects before correlation in a, average correlation matrices in b, one corrected population (20260713) in c. Current case-study inputs are not in the 14 tables. |

The [source validation record](../figure_reproduction/source_data/Tables/three_seed_validation_20260817/README.md)
documents the checkpoint comparison, not an alternative estimate of test
performance. The overall cross-cell table includes the 12 previously omitted
scPLAD and PIE standard deviations; its point estimates are unchanged.

## Inference scope

For the released 5,000-gene K562 split, set `paths.mean_bundle` in the K562
template to the absolute path of
`checkpoints/k562_only/mean_predictor_go_reactome_ensemble.pt`.
For other splits train a matched predictor on training data only. Supply a
prior CSV with both diffusion features and the predictor's GO/Reactome columns.
The K562 CLI uses `--mean-bundle PATH` to shift each group before scoring
and writing generated.h5ad. Omitting the flag gives raw diffusion. Do not
apply the standalone shift again. Three mean predictors in one bundle do
not replace independent diffusion runs.

The [3,352-gene transfer predictor](TRANSFER_MEAN.md) is available separately. Do not apply the
K562 bundle to transfer data. The control-draw tables support summary
checks, not full regeneration of all four models. See [release scope](CODE_RELEASE_UPDATE_20261030.md).
