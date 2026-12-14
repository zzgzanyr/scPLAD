"""Recover the locked browser model and validate all targets before publishing."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from predict_mean import BUNDLE, FORMAT, PRIOR, load_bundle, predict_delta

MANIFEST_HASH = "6586b6b8682b31a819a98d4748cf364a0fe8b655daa8286eff54f542fae8fb48"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected browser release: {path.name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--output", type=Path, default=BUNDLE)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    meta = json.loads(checked(args.assets / "manifest.json", MANIFEST_HASH))
    correction = meta["meanCorrection"]
    hashes = {name: meta["files"][name]["sha256"] for name in
              ("mean-predictor.onnx", "priors.f32", "control-means.f32")}
    raw = {name: checked(args.assets / name, digest) for name, digest in hashes.items()}
    controls = np.frombuffer(raw["control-means.f32"], "<f4").reshape(4, 3352)
    priors = np.frombuffer(raw["priors.f32"], "<f4").reshape(2164, 2336)
    table = pd.read_csv(PRIOR).set_index("condition", verify_integrity=True).loc[meta["targets"]]
    columns = [c for c in table if c not in ("gene", "split") and not c.startswith("depmap_")]
    np.testing.assert_array_equal(table[columns].to_numpy("float32"), priors)

    graph = onnx.load_from_string(raw["mean-predictor.onnx"]).graph
    tensors = {a.name: torch.from_numpy(onnx.numpy_helper.to_array(a).copy()) for a in graph.initializer}
    indices = torch.cat([tensors["val_2"], tensors["val_6"]])
    layers = {"go.0": "prior_layers.0", "reactome.0": "prior_layers.1",
              "control.0": "control", "head.0": "head1", "head.3": "head2"}
    members = []
    for i, (source, digest) in enumerate(correction["checkpointSha256"].items()):
        prefix = f"members.{i}."
        state = {f"{dst}.{key}": tensors[f"{prefix}{src}.{key}"]
                 for dst, src in layers.items() for key in ("weight", "bias")}
        members.append(dict(source=source, sha256=digest, state=state,
                            mean=tensors[prefix+"prior_mean"][indices],
                            std=tensors[prefix+"prior_std"][indices]))
    # ONNX shares identical scalar initializers across all three members.
    bundle = {k: tensors["members.0."+k] for k in ("control_mean", "control_std", "target_std")}
    bundle.update(format=FORMAT, members=members, genes=meta["genes"], source_hashes=hashes,
                  mixing=correction["mixingCoefficient"], feature_columns=[columns[i] for i in indices],
                  controls={c: torch.tensor(v) for c, v in zip(correction["contexts"], controls)})
    session = ort.InferenceSession(raw["mean-predictor.onnx"], providers=["CPUExecutionProvider"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = args.output if args.verify_only else Path(tmp) / "bundle.pt"
        if not args.verify_only:
            torch.save(bundle, path)
        saved = load_bundle(path)
        for key in ("genes", "feature_columns", "mixing", "source_hashes"):
            if saved[key] != bundle[key]:
                raise ValueError(f"Metadata mismatch: {key}")
        x = table[saved["feature_columns"]].to_numpy("float32")
        for context, control in zip(correction["contexts"], controls):
            np.testing.assert_array_equal(saved["controls"][context].numpy(), control)
            actual = predict_delta(saved, x, context)
            reference, = session.run(None, {"prior": priors, "control": np.tile(control, (len(x), 1))})
            np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=0, equal_nan=False)
            print(context, len(x), "max absolute delta error", np.max(np.abs(actual-reference)))
        if not args.verify_only:
            path.replace(args.output)


if __name__ == "__main__":
    main()
