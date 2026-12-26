"""Report gate and prediction movement for the two matched evidence pairs."""
import csv
from pathlib import Path
import sys

import numpy as np


def main():
    root = Path(__file__).resolve().parent / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "seed11")
    with (root / "gate_movement.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("arm", "comparator", "epoch", "mean_abs_gate_shift", "max_abs_gate_shift",
                         "mean_abs_probability_shift", "n_full_predictions_changed"))
        for arm, comparator in (("evidence", "agent"), ("evidence_drop", "agent_drop")):
            a = np.load(root / arm / "val_epochs.npz")
            b = np.load(root / comparator / "val_epochs.npz")
            np.testing.assert_array_equal(a["y"], b["y"])
            for ep, (g1,g0,p1,p0) in enumerate(zip(a["gates"][:,0], b["gates"][:,0],
                                                   a["prob"][:,0], b["prob"][:,0]), 1):
                diff = np.abs(g1-g0)
                writer.writerow((arm, comparator, ep, diff.mean(), diff.max(), np.abs(p1-p0).mean(),
                                 (p1.argmax(1) != p0.argmax(1)).sum()))


if __name__ == "__main__":
    main()

