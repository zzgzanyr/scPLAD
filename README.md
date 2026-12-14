<p align="center">
  <img src="docs/assets/scplad-logo.png" width="104" alt="scPLAD logo">
</p>

<h1 align="center">scPLAD</h1>

This repository consolidates the code, portable experiment configurations,
evaluation outputs, ablations, external baselines and figure-reproduction
materials used by the scPLAD manuscript. Large datasets and selected manuscript
checkpoints are distributed separately through the
[scPLAD Hugging Face release](https://huggingface.co/zhangzhigang/scPLAD).

## Model overview

<p align="center">
  <a href="docs/assets/scplad-graphical-abstract.pdf">
    <img src="docs/assets/scplad-graphical-abstract.png" width="100%" alt="Graphical overview of the scPLAD architecture, mean correction, and multilevel evaluation">
  </a>
</p>

scPLAD combines prior-informed mean-response prediction with diffusion-based
single-cell population generation, then evaluates both average responses and
population-level structure. Select the figure to open the full-resolution PDF.

## [Interactive demo](https://scplad.net/workbench/index.html)

<p align="center">
  <a href="https://scplad.net/workbench/index.html">
    <img src="docs/assets/scplad-response-lab.png" width="100%" alt="Current scPLAD Response Lab workbench">
  </a>
</p>

The [scPLAD Response Lab](https://scplad.net/workbench/index.html) provides an
interactive view of supported cellular contexts, perturbation-response
generation, single-cell expression profiles, and biological priors. Model
inference runs locally in a compatible browser.

The archive covers two tasks:

1. `k562_only`: held-out perturbation generation within the K562 background.
2. `cross_cell_line`: K562 perturbation generation from source-cell-line data,
   with K562 control cells providing the target context.

## Quick start

### 1. Clone and create an environment

```bash
git clone https://github.com/zzgzanyr/scPLAD.git
cd scPLAD
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r figure_reproduction/requirements-figures.txt
```

### 2. Verify the code-only checkout

```bash
bash bin/verify_archive.sh --mode lightweight
```

This runs the metric unit tests, validates the figure/table registry, and
checks the compact archived assets. It does not download large data or train a
model.

### 3. Check the current six-figure manuscript without a GPU

See the [figure and seed guide](docs/MANUSCRIPT.md) for the scope of the
release. Verify all 14 CSV hashes and recompute four Fig. 4a scPLAD estimates:

```bash
python3 bin/check_manuscript.py
```

### Historical five-figure rendering workflow

This command is for the July archive, not the current six figures.

```bash
cd figure_reproduction
python reproducibility/scplad_repro.py \
  --config reproducibility/configs/provided_results.json \
  --stages figures
```

The regenerated SVG, PDF, PNG, and TIFF panels are written under
`figure_reproduction/reproduced/Fig1` through `Fig5`. The command uses the
distributed compact source data and does not overwrite the canonical figure
archive.

### 4. Inspect a full custom-data run before training

```bash
cd figure_reproduction
cp reproducibility/configs/custom_data.template.json my_run.json
# Edit the absolute input paths in my_run.json, then validate the plan:
python reproducibility/scplad_repro.py --config my_run.json --validate-only
python reproducibility/scplad_repro.py --config my_run.json --stages all --dry-run
```

Training is never started by the commands above. After the paths and generated
command plan have been checked, add `--allow-training` to explicitly authorize
the training stages. See the [detailed usage guide](docs/USAGE_GUIDE.md) for
input contracts, stage-by-stage commands, output locations, cross-cell-line
configuration, and troubleshooting.

## Data and checkpoints

- Portable K562 mean-response ensemble (three model states in one file):
  [`checkpoints/k562_only/mean_predictor_go_reactome_ensemble.pt`](checkpoints/k562_only/mean_predictor_go_reactome_ensemble.pt)
- K562-only data: [`datasets/k562_only`](https://huggingface.co/zhangzhigang/scPLAD/tree/main/datasets/k562_only)
- Cross-cell-line data: [`datasets/cross_cell_line`](https://huggingface.co/zhangzhigang/scPLAD/tree/main/datasets/cross_cell_line)
- K562-only model assets: [`k562_only`](https://huggingface.co/zhangzhigang/scPLAD/tree/main/k562_only)
- Cross-cell-line model assets: [`cross_cell_line`](https://huggingface.co/zhangzhigang/scPLAD/tree/main/cross_cell_line)

Download the complete release into a local directory:

```bash
hf download zhangzhigang/scPLAD --local-dir external/scPLAD-assets
```

To download only one task, use an include pattern, for example:

```bash
hf download zhangzhigang/scPLAD \
  --include "datasets/cross_cell_line/*" "cross_cell_line/*" \
  --local-dir external/scPLAD-assets
```

After downloading, set configuration paths to the corresponding files under
`external/scPLAD-assets/`. No access to the authors' compute environment is
required.

For the **3,352-gene transfer task**, use the [standalone PyTorch ensemble](checkpoints/cross_cell_line/mean_predictor_go_reactome_ensemble.pt)
and [inference and verification instructions](docs/TRANSFER_MEAN.md).
This is the Response Lab inference export, not a training checkpoint.

The current within-K562 prediction protocol applies a separately trained
GO+Reactome condition-mean predictor to the generated populations with a fixed
mixing coefficient of `0.75`. The released bundle contains all three model
states, feature and gene orders, control mean, and normalization statistics.
See [mean correction and FCS](docs/MEAN_CORRECTION_AND_FCS.md) for the exact
transformation, retraining/export commands, and the Fidelity-Coverage Score
definition.

## Design rules

- Large AnnData files and manuscript checkpoints are hosted on Hugging Face
  rather than duplicated in this Git repository.
- Public biological-prior tables required by training are copied under `data/priors/`.
- Use `figure_reproduction/source_data/current_manuscript/` for current tables.
  Earlier results under `results/` may use different protocols.
- `scripts/` contains portable copies of the curated data-preparation,
  training, inference, evaluation, and ablation entry points.
- `checkpoints/k562_only/` contains the compact self-contained mean-response
  ensemble used by the current K562 correction protocol.
- `src/scplad_transport/` contains the shared model implementation imported by
  the training and inference entry points.
- `figure_reproduction/` contains the historical Figures 1-5, compact source
  data, panel-level provenance registry, plotting scripts, and one executed
  Jupyter notebook per main figure.

## Two reproduction routes

### Render the historical panels from provided results

This route does not train a model or require a GPU:

```bash
cd figure_reproduction
python3 -m pip install -r requirements-figures.txt
python3 reproducibility/scplad_repro.py \
  --config reproducibility/configs/provided_results.json \
  --stages figures
```

The runner regenerates all 26 standalone subpanels in SVG, PDF, PNG and TIFF.
It does not assemble a combined manuscript PDF. Notebook execution is
in-memory by default; set `SCPLAD_SAVE_EXECUTED_NOTEBOOKS=1` only when outputs
should be saved into the notebook files.

### Run scPLAD with prepared custom data

Choose the K562 or cross-cell-line template under
`figure_reproduction/reproducibility/configs/`, replace the input paths, and
inspect the complete command chain:

```bash
cd figure_reproduction
python3 reproducibility/scplad_repro.py \
  --config my_run.json \
  --stages all \
  --dry-run
```

The custom workflow validates the AnnData and biological-prior inputs, trains
PatchAE, trains the control-anchored latent displacement model, generates
single-cell predictions, evaluates mean response, DE recovery, ERC and CSA,
and exports a vector summary. Training must be enabled explicitly with
`--allow-training`.

The K562 template applies mean correction before evaluation. Supply a bundle
trained on the matching training split; never reuse the paper bundle on a
different split. The cross-cell-line custom runner produces raw diffusion
outputs; [transfer correction](docs/TRANSFER_MEAN.md) is a separate step.
The compact tables alone cannot regenerate all current panels or train models.

## Start here

- `docs/BASELINE_RECOVERY_20260904.md`: recovered baseline code and actual-run parameters.
- `manifest/baseline_runs.tsv`: eight baseline model/task and diagnostic evidence records.
- `docs/CODE_RELEASE_UPDATE_20261030.md`: scope and remaining boundaries of
  the mean-correction and current metric release.
- `docs/MEAN_CORRECTION_AND_FCS.md`: portable mean predictor, fixed correction,
  and Fidelity-Coverage Score definitions.
- `figure_reproduction/source_data/current_manuscript/`: 14 compact current
  manuscript source-data tables, data dictionary, and checksums.

- `docs/LOCAL_REPRODUCTION_ASSETS_20260904.md`: local configuration and compact-input audit.
- `manifest/portable_configs.tsv`: ten archive-relative experiment parameter specifications.
- `manifest/small_assets_20260904.json`: verified sources and hashes for the local priors and gene orders.

- `docs/DIRECTORY_LAYOUT.md`: directory responsibilities.
- `docs/SOURCE_PROVENANCE.md`: public release layout and provenance policy.
- `docs/RESULTS_CATALOG.md`: current manuscript result families.
- `docs/EXPERIMENT_REGISTRY.md`: experiment names, objectives, code, data,
  checkpoints, and results.
- `configs/path_registry.yaml`: canonical repository and Hugging Face paths.
- `manifest/files.tsv`: generated file inventory.
- `manifest/experiments.tsv`: machine-readable experiment registry.
- `manifest/checksums.sha256`: checksums for available copied core data and checkpoints (not a promise that omitted files are present).
- `figure_reproduction/manifests/PANEL_REPRODUCIBILITY.tsv`: links every
  historical panel to experiment IDs, data, training/evaluation entry points,
  plotting code, and canonical assets.
- `bin/verify_archive.sh`: use `--mode lightweight` for a code-only checkout
  and `--mode full` after downloading AnnData files and checkpoints. The
  default `auto` mode selects the appropriate check from the files present.

External datasets and checkpoints are treated as read-only inputs.

## Reproduction fixes (2026-09-04)

See [the repair and validation notes](docs/REPRODUCIBILITY_FIXES_20260904.md)
for input contracts, task-specific settings, VAE source provenance, and remaining
limits of the legacy raw-data/prior builders. No training result was changed.
Figure 1 requires Inkscape on PATH, or an explicit `INKSCAPE_BINARY` path.

## License

scPLAD-authored software, configuration, and documentation are released under
the [Apache License 2.0](LICENSE). Third-party baseline snapshots, external
datasets, biological-prior resources, and derived assets retain their original
licenses and usage terms; see [the license-scope notice](THIRD_PARTY_LICENSES.md)
and [source-provenance documentation](docs/SOURCE_PROVENANCE.md).
