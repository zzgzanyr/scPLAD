# Code release update (2026-10-30)

This update closes the portable implementation gap for the current K562
condition-mean correction and adds the current distribution-oriented
evaluation entry points. A follow-up commit adds 14 compact manuscript
source-data CSV files under `figure_reproduction/source_data/current_manuscript/`.

## Included

- Three-seed GO+Reactome mean-response ensemble in one self-contained bundle.
- Training, legacy-checkpoint export, loading, and fixed-0.75 correction code.
- K562 and cross-cell-line RCF/OCC/FCS evaluation with gene-order checks.
- Interval agreement, subpopulation mapping, empirical-residual baseline, and
  label-permutation evaluation scripts that accept explicit input paths.
- Mean-correction evaluation and compact CPU regression tests.

All newly released Python entry points pass parsing and `--help` smoke tests.
The mean bundle reproduces the archived 272-condition ensemble means with a
maximum absolute difference of `4.7683716e-7`.

## Deliberately deferred

- Large generated-cell matrices and additional complete per-condition outputs
  beyond the 14 compact released tables.
- Historical shell launchers containing author-server absolute paths.
- Control-cell-count launchers that still dynamically import private server
  modules; only the portable summary verifier is included.
- New figure assembly entry points whose compact source tables are not part of
  this update.
- At that release only the within-K562 bundle was available. The subsequent
  [transfer inference export](TRANSFER_MEAN.md) is now available separately.

These exclusions prevent path-bound or incomplete scripts from being presented
as independent reproduction entry points.
