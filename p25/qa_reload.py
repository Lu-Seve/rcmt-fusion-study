"""Replay 16 selected checkpoints using GPU cache plus independent CPU metrics."""
from pathlib import Path
import json

import numpy as np
import torch

import train
from evidence_fusion import EvidenceFusion

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs/seed11"

def main():
    torch.set_num_threads(1)
    ns = train.p2.load_cells()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = ns["device"]
    source = train.p2.build(ns, "agent", device)
    x, y, labels = train.p2.encode(source, train.p2.cohort("val", ns, device))
    evidence = train.evidence_logits(x, y)
    reference = json.loads((train.P2 / "frozen_agent11/meta.json").read_text())
    assert [train.digest(a) for a in (x, y, labels)] == reference["cache_hash"][3:]
    valid = tuple(a.cpu() for a in (x, y, labels, evidence))
    for name, (kind, use_evidence, _) in train.ARMS.items():
        run = RUN / name
        model = train.p2.build(ns, "fixed" if kind == "fixed" else "agent", "cpu")
        if use_evidence:
            model.transformer = EvidenceFusion.from_base(model.transformer)
        result = json.loads((run / "result.json").read_text())["validation"]
        with np.load(run / "val_epochs.npz") as stored:
            amounts = []
            for selection in ("full", "mean"):
                model.load_state_dict(torch.load(run / f"best_{selection}.pth",
                                                 map_location="cpu", weights_only=True), strict=True)
                assert train.p2.frozen_hash(model) == reference["frozen"]
                score, probabilities, _ = train.validate(model, valid, kind, use_evidence)
                expected = stored["prob"][result[selection]["epoch"]-1]
                np.testing.assert_allclose(probabilities, expected, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(probabilities.argmax(-1), expected.argmax(-1))
                np.testing.assert_allclose(score, result[selection]["f1"], atol=1e-10)
                amounts.append(np.max(np.abs(probabilities-expected)))
        print(name, amounts, flush=True)

if __name__ == "__main__":
    main()
