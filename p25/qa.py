"""Independent P2.5 verification. Run with RCMT_work's existing venv."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RUN = HERE / "runs/seed11"
SCENARIOS = ("full", "no_mri", "no_rna")
LABELS = [0, 1, 2, 3]

def load(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_dev_data():
    source = WORK / "runs/paired_pre"
    manifest = load(source / "inputs.json")
    overlap = WORK / "processed_data/PPMI/overlap"
    assert len(manifest) == 6 and all("_train" in key or "_val" in key for key in manifest)
    for key, digest in manifest.items():
        assert sha(overlap / key) == digest, key
    train = pd.read_csv(overlap / "y_train.csv")
    val = pd.read_csv(overlap / "y_val.csv")
    key = "PATNO Visit"
    assert (len(train), len(val)) == (201, 44)
    assert len(set(train[key])) == 201 and len(set(val[key])) == 44
    assert set(train[key]).isdisjoint(val[key])
    for mod in ("MRI", "Transcriptomics"):
        assert sha(source / f"{mod}.pth") == load(source / f"{mod}.json")["sha256"]
    return val.label.to_numpy()

def measure(y, probability):
    assert probability.shape == (250, 3, 44, 4), probability.shape
    assert np.isfinite(probability).all() and (probability >= 0).all()
    np.testing.assert_allclose(probability.sum(-1), 1, atol=1e-6)
    return np.asarray([
        [f1_score(y, cls, labels=LABELS, average="macro", zero_division=0) for cls in epoch]
        for epoch in probability.argmax(-1)
    ])

def audit(arm, y, probability, f1, result):
    rows = []
    for rule, selection in [("full", f1[:, 0]), ("mean", f1.mean(axis=1))]:
        best = selection.argmax()
        near = f1[max(0, best-4):best+5]
        record = result[rule]
        assert record["epoch"] == best+1
        np.testing.assert_allclose(record["f1"], f1[best], atol=1e-10)
        np.testing.assert_allclose(record["neighbor_mean_f1"], near.mean(axis=0), atol=1e-10)
        for j, scenario in enumerate(SCENARIOS):
            auc = roc_auc_score(y, probability[best, j], labels=LABELS, multi_class="ovr")
            np.testing.assert_allclose(auc, record["details"][j]["macro_auc"], atol=1e-10)
            rows.append(dict(arm=arm, rule=rule, epoch=best+1, scenario=scenario,
                             n=len(y), macro_f1=f1[best, j], macro_auc=auc,
                             near_epoch_f1=near[:, j].mean(), last25_f1=f1[-25:, j].mean(),
                             f1_drop=f1[best, 0]-f1[best, j]))
    return rows

def main():
    y = verify_dev_data()
    masks = np.load(RUN / "mask_ids.npy")
    rng = np.random.default_rng(202611)
    np.testing.assert_array_equal(masks, rng.choice(3, size=(250, 201), p=[.6, .2, .2]))
    counts = np.bincount(masks.ravel())
    np.testing.assert_array_equal(counts, load(RUN / "mask_protocol.json")["counts"])
    print("mask counts", counts)
    rows = []
    ref = load(WORK / "p2/frozen_agent11/meta.json")
    evidence_hash = None
    for path in sorted(RUN.glob("*/val_epochs.npz")):
        arm = path.parent.name
        meta = load(path.parent / "meta.json")
        assert meta["seed"] == 11 and meta["max_epochs"] == 250
        assert meta["use_drop"] == arm.endswith("_drop")
        assert meta["use_evidence"] == arm.startswith("evidence")
        for key in ("cache_hash", "frozen", "orders_sha256"):
            assert meta[key] == ref[key]
        baseline = "fixed" if arm.startswith("fixed") else "agent"
        initial_ref = load(WORK / f"p2/frozen_{baseline}11/meta.json")["initial"]
        assert meta["initial_before_evidence"] == initial_ref
        for module in ("rna", "mri", "head"):
            assert meta["initial"][module] == initial_ref[module]
        assert meta["drop_codes_sha256"] == sha(RUN / "mask_ids.npy")
        if evidence_hash is None:
            evidence_hash = meta["evidence_hashes"]
        assert evidence_hash == meta["evidence_hashes"]
        with np.load(path) as arr:
            np.testing.assert_array_equal(arr["y"], y)
            assert tuple(arr["conditions"]) == SCENARIOS
            probability = arr["prob"]
            gates = arr["gates"]
        if gates.shape[-1]:
            np.testing.assert_allclose(gates.sum(-1), 1, atol=1e-6)
            np.testing.assert_array_equal(gates[:, 1], np.tile([1,0], (250,44,1)))
            np.testing.assert_array_equal(gates[:, 2], np.tile([0,1], (250,44,1)))
        f1 = measure(y, probability)
        epochs = pd.read_csv(path.parent / "epochs.csv")
        assert len(epochs) == 250 and np.isfinite(epochs.loss).all()
        np.testing.assert_allclose(f1, epochs[list(SCENARIOS)].to_numpy(), atol=1e-10)
        if arm in ("agent", "fixed"):
            replay = pd.read_csv(WORK / f"p2/frozen_{arm}11/epochs.csv")
            np.testing.assert_allclose(replay.val_single_f1, epochs.full, atol=1e-10)
        rows.extend(audit(arm, y, probability, f1, load(path.parent / "result.json")["validation"]))
    assert len(rows) == 48, len(rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "audit.csv", index=False)
    print(frame.to_string(index=False))

if __name__ == "__main__":
    main()
