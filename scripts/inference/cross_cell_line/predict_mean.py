"""Standalone transfer ensemble. The input CSV uses raw, named prior features."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from scplad_transport.mean_correction import MeanResponsePredictor, feature_rows_for_conditions

BUNDLE = ROOT / "checkpoints/cross_cell_line/mean_predictor_go_reactome_ensemble.pt"
PRIOR = ROOT / "data/priors/cross_cell_line/pathway/gene_condition_features_bioprior_go256_reactome256_esm3pca256_string_omnipath_grn_complex_depmap.csv"
FORMAT = "scplad.transfer.mean.v1"


def load_bundle(path=BUNDLE):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format") != FORMAT or len(bundle["members"]) != 3:
        raise ValueError("Expected the three-member transfer mean bundle")
    return bundle


@torch.inference_mode()
def predict_delta(bundle, features, context):
    x = torch.as_tensor(features, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != len(bundle["feature_columns"]) or not torch.isfinite(x).all():
        raise ValueError("Expected finite raw features in bundle column order")
    control = bundle["controls"][context]
    ctrl = (control - bundle["control_mean"]) / bundle["control_std"]
    model = MeanResponsePredictor(genes=len(control)).eval()
    outputs = []
    for member in bundle["members"]:
        model.load_state_dict(member["state"])
        prior = (x - member["mean"]) / member["std"]
        outputs.append(model(prior, ctrl.expand(len(x), -1)) * bundle["target_std"])
    return torch.stack(outputs).mean(0).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, choices=["K562", "RPE1", "HepG2", "Jurkat"])
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--features", type=Path, default=PRIOR)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = load_bundle(args.bundle)
    features = feature_rows_for_conditions(bundle, pd.read_csv(args.features), args.conditions)
    delta = predict_delta(bundle, features, args.context)
    target = delta + bundle["controls"][args.context].numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, delta=delta, target_mean=target, genes=bundle["genes"],
                        conditions=args.conditions, context=args.context, mixing=bundle["mixing"])


if __name__ == "__main__":
    main()
