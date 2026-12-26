"""Cross-check frozen classifier logits against original unimodal notebooks."""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "p2"))
import frozen as p2
from pretrain_ppmi import SPECS

from evidence_fusion import routing_evidence


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ns = p2.load_cells()
    device = ns["device"]
    paired = p2.build(ns, "orig", device)
    branches = []
    for modality, (name, index, digest, *_) in SPECS.items():
        path = ROOT / f"upstream/drawing/PPMI/evaluation_{name}.ipynb"
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest().upper() == digest
        exec(compile("".join(json.loads(raw)["cells"][index]["source"]), str(path), "exec"), ns)
        mri = modality == "MRI"
        branch = (ns["new_AttentionMultiScaleCNN"](num_classes=4) if mri
                  else ns["NeuralNetwork"](1500, num_classes=4)).to(device)
        path = p2.WEIGHTS / f"{modality}.pth"
        assert p2.sha(path) == json.loads(path.with_suffix(".json").read_text())["sha256"]
        state = torch.load(path, map_location=device, weights_only=True)
        branch.load_state_dict(state, strict=True)
        branch.eval().requires_grad_(False)
        key = "fc" if mri else "fc4"
        branches.append((branch, state[f"{key}.weight"], state[f"{key}.bias"], mri))

    for split in ("train", "val"):
        cohort = p2.cohort(split, ns, device)
        cache = p2.encode(paired, cohort, serial=True)
        logits = []
        for i, (branch, weight, bias, mri) in enumerate(branches):
            raw_out = torch.cat([branch(row) for row in cohort[i].split(1)])
            cached = torch.cat([F.linear(row, weight, bias) for row in cache[i].split(1)])
            actual = cached if mri else cached.softmax(dim=-1)
            torch.testing.assert_close(actual, raw_out, atol=1e-6, rtol=1e-5)
            print(split, "MRI logits" if mri else "RNA probs", "max error", (actual-raw_out).abs().max().item())
            logits.append(cached)
        evidence_logits = torch.stack(logits, dim=1)
        mask = torch.ones((len(evidence_logits), 2), device=device, dtype=torch.bool)
        evidence = routing_evidence(evidence_logits, mask)
        print(split, "n", len(evidence_logits), "evidence columns RNA/MRI max, RNA/MRI entropy, JSD")
        print("  mean", evidence.mean(dim=0).tolist())
        print("  stdev", evidence.std(dim=0).tolist())


if __name__ == "__main__":
    check()
