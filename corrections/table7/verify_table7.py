"""Verify the 2022 evaluation records and reproduce Table 7 with Python 3.10+.

Optional --arrays DIR checks the original forecasts with NumPy. No model code
is imported. All inputs are read-only.
"""

import argparse
import csv
import hashlib
import io
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = {
    "ETO-ESN": "pesn",
    "ETO-CNN": "pcnn",
    "ETO-CESN": "pces",
    "ETO-ESCN": "pesc",
    "ETO-CCESN": "peto",
}
METRICS = ("MAPE", "SMAPE", "RMSE", "NRMSE")
RUN_IDS = list(range(15))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_inputs():
    lines = (HERE / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    hashes = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    files = [
        "table7_scores.csv",
        "archive/pa.arch.csv",
        "archive/pa-arch-git.png",
        "archive/thesis-table-6-6.png",
    ]
    for code in METHODS.values():
        files.extend(f"archive/{part}/h1.{code}.eval.log" for part in ("runs", "summary"))
    for name in files:
        data = (HERE / name).read_bytes()
        # Normalize Git line endings only for text. Hash both screenshots byte for byte.
        if name.endswith((".csv", ".log")):
            data = data.replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == hashes.get(name), f"File changed: {name}")


def verify_records(code, rows, aggregate):
    """Require the CSV to contain exactly the runs in the original evaluation log."""
    name = f"h1.{code}.eval.log"
    runs = (HERE / "archive" / "runs" / name).read_text(encoding="utf-8")
    summary = (HERE / "archive" / "summary" / name).read_text(encoding="utf-8")
    for text in (runs, summary):
        check(f"Model: {code}" in text and "[2022-12-21 " in text, name)

    records = re.findall(
        r"Trail-id:\s*(\d+)\n[^\n]*smape:\s*([\d.]+)\n[^\n]*nrmse:\s*([\d.]+)", runs
    )
    ids = [int(i) for i, _, _ in records]
    check(ids == RUN_IDS, f"Unexpected run IDs in {name}")
    check(sorted(int(row["trial_id"]) for row in rows) == ids, f"CSV run IDs differ from {name}")
    by_id = {int(row["trial_id"]): row for row in rows}

    # The 2022 records used four significant digits. Compare only at that precision.
    for i, smape, nrmse in records:
        for key, value in (("SMAPE", smape), ("NRMSE", nrmse)):
            calculated = float(by_id[int(i)][key])
            check(float(f"{calculated:.4g}") == float(value), f"{code} {i} {key} mismatch")

    selected = [by_id[i] for i in ids]
    for key in ("smape", "nrmse"):
        values = [float(row[key.upper()]) for row in selected]
        mean = float(f"{statistics.mean(values):.4g}")
        sd = float(f"{statistics.stdev(values):.4g}")
        match = re.search(rf"Testing {key}\s+Mean:\s*([\d.]+)\s+Std:\s*([\d.]+)", summary)
        check(match and (mean, sd) == tuple(map(float, match.groups())), f"{name} {key}")
        check(mean == float(aggregate[key]), f"pa.arch.csv mismatch for {code} {key}")
    return selected


def verify_array(folder, row):
    import numpy as np

    path = folder / row["method"] / (row["trial_id"] + ".npy")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == row["prediction_file_sha256"], path)
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    check(arr.shape == (2, 19964, 1) and np.isfinite(arr).all(), path)
    y, p = arr[:, :, 0].astype("<f8")
    for values, key in ((y, "target_f64_sha256"), (p, "forecast_f64_sha256")):
        check(hashlib.sha256(values.tobytes()).hexdigest() == row[key], f"{path} {key}")

    mask = y != 0
    error = y - p
    rmse = np.sqrt(np.mean(error**2))
    scores = (
        np.abs(error[mask] / y[mask]).mean(),
        np.abs(error[mask] / (y[mask] + p[mask])).mean(),
        rmse,
        rmse / y.std(ddof=0),
    )
    for key, value in zip(METRICS, scores):
        check(math.isclose(value, float(row[key]), rel_tol=1e-12), f"{path} {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, help="Original NPY files under DIR/METHOD/ID.npy")
    args = parser.parse_args()
    check_inputs()
    scores = read_csv(HERE / "table7_scores.csv")
    archived = read_csv(HERE / "archive" / "pa.arch.csv")
    means = {r["Method"]: r for r in archived}
    check(len(archived) == 5 and set(means) == set(METHODS.values()), "Historical rows")
    expected = len(METHODS) * len(RUN_IDS)
    check(len(scores) == len({r["forecast_f64_sha256"] for r in scores}) == expected, "Forecast count")

    print("Method      MAPE (SD)             SMAPE (SD)            RMSE (SD)")
    for method, code in METHODS.items():
        rows = [r for r in scores if r["method"] == method]
        selected = verify_records(code, rows, means[code])
        for row in rows:
            check(all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in METRICS), method)
            if args.arrays:
                verify_array(args.arrays, row)
        cells = []
        for key in METRICS[:3]:
            values = [float(row[key]) for row in selected]
            cells.append(f"{statistics.mean(values):.2E} ({statistics.stdev(values):.2E})")
        print(f"{method:11}", "   ".join(cells))

    print(f"Verified {expected} historical SMAPE/NRMSE pairs and the five archived summaries.")
    if args.arrays:
        print(f"Verified all {expected} original file hashes and recomputed all four scores per file.")
    else:
        print("Aggregated the supplied scores. Use --arrays DIR to check original forecasts.")


if __name__ == "__main__":
    main()
