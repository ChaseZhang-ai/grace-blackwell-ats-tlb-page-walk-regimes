"""Validate the experiment layout and independently recompute the model fit."""
import csv
from pathlib import Path
from statistics import mean, stdev
import sys

# Expected row counts, in section order, including pilot and superseded panels.
LAYOUT = {
    "round01_pilot": ("PILOT", [29, 12, 12]),
    "round02_diag_cliff": ("DIAG", [8, 22]),
    "round03_exp1_microarch": ("EXP1", [18, 29, 40, 18]),
    "round03_exp1d_spatial_reuse": ("EXP1D", [18]),
    "round04_exp2_multi_gpu_numa_zipf": ("EXP2", [40, 24, 6]),
    "round05_exp3_real_workloads": ("EXP3", [60]),
}


def validate(folder):
    tables = {}
    for name, (marker, counts) in LAYOUT.items():
        path = folder / (name + ".log")
        lines = path.read_text().strip().splitlines()
        if lines[-1] != marker + "_DONE":
            raise ValueError(f"{path}: incomplete run")
        sections = []
        for line in lines[:-1]:
            if line.startswith("==="):
                key = line.split()[1]
                if key in tables:
                    raise ValueError(f"Duplicate section {key}")
                sections.append([])
                tables[key] = sections[-1]
                header = None
            elif line.strip() and not line.startswith("DEVICE_INFO"):
                fields = next(csv.reader([line]))
                if header is None:
                    header = fields
                else:
                    sections[-1].append(dict(zip(header, fields, strict=True)))
        actual = list(map(len, sections))
        if actual != counts:
            raise ValueError(f"{name}: expected {counts}, found {actual}")
    print(f"{len(tables)} sections, {sum(map(len, tables.values()))} rows")
    return tables


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data"
    tables = validate(folder)
    rates = [1000 * float(row["gops"]) * (1 - 16 / int(row["size_gb"]))
             for row in tables["PART2_FINE_CLIFF_SWEEP"]
             if row["mode"] == "ats_64k" and int(row["size_gb"]) > 16]
    mu = mean(rates)
    metrics = (mu, stdev(rates), mean(abs(mu / r - 1) for r in rates) * 100)
    print("ATS: %.2f +/- %.2f M walks/s, MAPE %.2f%%" % metrics)
    if len(sys.argv) == 1 and tuple(round(x, 2) for x in metrics) != (24.68, 0.39, 1.27):
        raise ValueError("Reference fit changed")
