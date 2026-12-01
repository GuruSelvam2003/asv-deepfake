"""Collect EER, AUC, accuracy from all run directories into a comparison table.

Example:
    python tools/collect_results.py --runs runs
"""
import argparse
import glob
import json
import os

import pandas as pd


def main(a):
    rows = []
    for mfile in sorted(glob.glob(os.path.join(a.runs, "*/metrics.json"))):
        run = os.path.basename(os.path.dirname(mfile))
        with open(mfile) as f:
            m = json.load(f)
        for split, vals in m.items():
            row = {"run": run, "split": split}
            row.update({k: round(v, 4) if isinstance(v, float) else v
                        for k, v in vals.items()})
            rows.append(row)
    if not rows:
        print("No metrics.json files found in", a.runs)
        return
    df = pd.DataFrame(rows)
    out = os.path.join(a.runs, "results_table.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    main(ap.parse_args())
