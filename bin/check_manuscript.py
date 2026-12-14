"""Verify the current source tables without training or third-party packages."""

import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "figure_reproduction/source_data/current_manuscript"


def rows(name):
    with (DATA / f"supplementary_{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    hashes = (DATA / "checksums.sha256").read_text().splitlines()
    if len(hashes) != 14 or {line.split()[1] for line in hashes} != {p.name for p in DATA.glob("*.csv")}:
        raise ValueError("Expected 14 registered source tables")
    for line in hashes:
        digest, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    print("14 source tables verified")
    seeds = [r for r in rows("seed_stability_source_data") if r["task"] == "Cross-cell K562"]
    if sorted(r["seed"] for r in seeds) != ["20260601", "20260713", "20260714"]:
        raise ValueError("Unexpected transfer seeds")
    overall = [r for r in rows("crosscell_complete_numeric_record")
               if r["block"] == "overall" and r["model"] in ("scPLAD", "PIE")]
    if len(overall) != 12 or not all(r["sd"] for r in overall):
        raise ValueError("Incomplete scPLAD or PIE summary")
    if any(r["conditions"] != "1086" for r in seeds + overall):
        raise ValueError("Unexpected transfer cohort")
    for key, metric in [("delta_pcc", "delta_pcc"), ("delta_spearman", "delta_spearman"),
                        ("top100_response_overlap", "top100_de_overlap"), ("response_auprc", "auprc")]:
        values = [float(r[key]) for r in seeds]
        record, = [r for r in overall if r["model"] == "scPLAD" and r["metric"] == metric]
        if (round(mean(values), 4), round(stdev(values), 4)) != (float(record["estimate"]), float(record["sd"])):
            raise ValueError(f"Seed summary mismatch: {metric}")
        print(f"{metric}: {mean(values):.4f} +/- {stdev(values):.4f}")


if __name__ == "__main__":
    main()
