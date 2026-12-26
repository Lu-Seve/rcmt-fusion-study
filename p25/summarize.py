"""Summarize validation arms and check historical complete-input replays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from train import ARMS, P25


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="seed11")
    args = parser.parse_args()
    output = P25 / "runs" / args.tag
    records = {}
    for arm in ARMS:
        folder = output / arm
        records[arm] = json.loads((folder / "result.json").read_text())["validation"]
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("arm", "criterion", "epoch", "full", "no_mri", "no_rna", "missing_mean",
                         "three_mean", "window_full", "window_no_mri", "window_no_rna", "window_missing_mean"))
        for arm, selection in records.items():
            for key, item in selection.items():
                window = item["neighbor_mean_f1"]
                writer.writerow((arm,key,item["epoch"],*item["f1"],item["missing_mean"],item["three_mean"],
                                 *window,float(np.mean(window[1:]))))
    prior = P25.parent / "p2_diag" / "train"
    for arm in ("agent", "equal"):
        with (prior / arm / "epochs.csv").open() as file:
            old = list(csv.DictReader(file))
        with (output / arm / "epochs.csv").open() as file:
            new = list(csv.DictReader(file))
        delta = {name: max(abs(float(a[name])-float(b[name])) for a, b in zip(old, new))
                 for name in ("loss", "train_f1")}
        delta["full_f1"] = max(abs(float(a["val_single_f1"])-float(b["full"])) for a, b in zip(old,new))
        print(arm, "maximum replay differences", delta)
    with (output / "paired_effects.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("treatment", "comparator", "criterion", "full_pp", "no_mri_pp", "no_rna_pp",
                         "missing_mean_pp", "window_full_pp", "window_missing_mean_pp"))
        pairs = [
            ("evidence","agent"),("agent_drop","agent"),("evidence_drop","agent_drop"),
            ("evidence_drop","evidence"),("evidence_drop","agent"),
            ("evidence_drop","equal_drop"),("evidence_drop","fixed_drop"),
            ("equal_drop","equal"),("fixed_drop","fixed"),
        ]
        for treated, comparator in pairs:
            for criterion in ("full","mean"):
                a, b = records[treated][criterion], records[comparator][criterion]
                diff = 100*(np.array(a["f1"])-np.array(b["f1"]))
                window = 100*(np.array(a["neighbor_mean_f1"])-np.array(b["neighbor_mean_f1"]))
                writer.writerow((treated,comparator,criterion,*diff,np.mean(diff[1:]),window[0],np.mean(window[1:])))


if __name__ == "__main__":
    cli()
