"""P2.5 validation-only factorial training."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

P25 = Path(__file__).resolve().parent
P2 = P25.parent / "p2"
sys.path.insert(0, str(P2))
import train_agent as p2


ARMS = {
    "agent": ("agent", False, False),
    "evidence": ("agent", True, False),
    "agent_drop": ("agent", False, True),
    "evidence_drop": ("agent", True, True),
    "equal": ("equal", False, False),
    "equal_drop": ("equal", False, True),
    "fixed": ("fixed", False, False),
    "fixed_drop": ("fixed", False, True),
}
CONDITIONS = ("full", "no_mri", "no_rna")
MODALITY_SEED = 202611
EVAL_MASKS = ((True, True), (True, False), (False, True))
# Drop codes are distinct from validation-condition order.
DROP_MASKS = ((True, True), (False, True), (True, False))


def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def evidence_logits(x, y):
    outputs = []
    for feat, name, attr in ((x, "Transcriptomics", "fc4"), (y, "MRI", "fc")):
        checkpoint = p2.WEIGHTS / f"{name}.pth"
        assert p2.sha(checkpoint) == json.loads(checkpoint.with_suffix(".json").read_text())["sha256"]
        weights = torch.load(checkpoint, map_location=feat.device, weights_only=True)
        outputs.append(torch.cat([
            torch.nn.functional.linear(row, weights[attr+".weight"], weights[attr+".bias"])
            for row in feat.split(1)
        ]))
    return torch.stack(outputs, dim=1)


def forward(model, x, y, mask, evidence, kind, use_evidence):
    a, b = model.plasma_modal.fc4(x), model.img_modal.fc(y)
    if kind == "fixed":
        if mask is None:
            u, v = model.transformer(a, b, layer_num=1)
        else:
            a = torch.where(mask[:, :1], a, torch.zeros_like(a))
            b = torch.where(mask[:, 1:], b, torch.zeros_like(b))
            u, v = model.transformer(a, b, layer_num=1)
            u = torch.where(mask[:, :1], u, torch.zeros_like(u))
            v = torch.where(mask[:, 1:], v, torch.zeros_like(v))
        merged = torch.cat((a, b, u, v), dim=1)
        gates = None
        kl = None
    elif kind == "equal":
        za, zb, _, available = model.transformer.evidence(a, b, mask)
        gates = available.to(a.dtype) / available.sum(dim=1, keepdim=True)
        a = torch.where(available[:, :1], a, torch.zeros_like(a))
        b = torch.where(available[:, 1:], b, torch.zeros_like(b))
        merged = torch.cat((a, b, gates[:, :1]*za, gates[:, 1:]*zb), dim=1)
        kl = None
    elif use_evidence:
        merged, gates, kl = model.transformer.head_input(a, b, available=mask, branch_logits=evidence)
    else:
        merged, gates, kl = model.transformer.head_input(a, b, mask)
    return model.mlp2(merged).softmax(dim=1), gates, kl


@torch.no_grad()
def validate(model, valid, kind, use_evidence):
    model.eval()
    x, y, labels, evidence = valid
    all_probs = []
    all_gates = []
    masks = torch.tensor(EVAL_MASKS, dtype=torch.bool, device=x.device)
    for k, mask in enumerate(masks.split(1)):
        probs, gates = [], []
        for a, b, logits in zip(x.split(1), y.split(1), evidence.split(1)):
            prob, gate, _ = forward(model, a, b, None if k == 0 else mask, logits, kind, use_evidence)
            probs.append(prob)
            if gate is not None:
                gates.append(gate)
        all_probs.append(torch.cat(probs))
        if gates:
            all_gates.append(torch.cat(gates))
    scores = torch.stack(all_probs).cpu().numpy()
    gates = torch.stack(all_gates).cpu().numpy() if all_gates else np.empty((3, len(x), 0))
    f1s = [f1_score(labels.cpu().numpy(), s.argmax(1), average="macro") for s in scores]
    assert np.isfinite(scores).all() and np.isfinite(gates).all()
    return np.asarray(f1s), scores, gates


def run(arm, ns, device, cache, reference, order, drop_codes, root, epochs):
    kind, use_evidence, use_drop = ARMS[arm]
    dest = root / arm
    dest.mkdir()
    ns["set_random_seed"](11)
    p2_kind = "fixed" if kind == "fixed" else "agent"
    model = p2.build(ns, p2_kind, device)
    initial = {name: p2.signature(module) for name, module in p2.modules(model).items()}
    assert initial == json.loads((P2 / f"frozen_{p2_kind}11" / "meta.json").read_text())["initial"]
    assert p2.frozen_hash(model) == reference["frozen"]
    if use_evidence:
        from evidence_fusion import EvidenceFusion
        model.transformer = EvidenceFusion.from_base(model.transformer)
    if not cache:
        for split in ("train", "val"):
            x, y, label = p2.encode(model, p2.cohort(split, ns, device))
            cache.append((x, y, label, evidence_logits(x, y)))
    train, valid = cache
    hashes = [digest(v) for row in cache for v in row[:3]]
    assert hashes == reference["cache_hash"]
    x, y, y_train, evidence = train
    y_val = valid[2].cpu().numpy()
    mask_table = torch.tensor(DROP_MASKS, device=device, dtype=torch.bool)
    assert drop_codes.shape == (len(order), len(x))
    drop_masks = mask_table[torch.as_tensor(drop_codes, device=device, dtype=torch.long)] if use_drop else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(reference["weights"], device=device))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    p2.save(dest / "meta.json", {
        "arm": arm, "kind": kind, "use_evidence": use_evidence, "use_drop": use_drop,
        "initial_before_evidence": initial,
        "initial": {name: p2.signature(module) for name, module in p2.modules(model).items()},
        "cache_hash": hashes, "evidence_hashes": [digest(v[3]) for v in cache],
        "frozen": reference["frozen"], "orders_sha256": reference["orders_sha256"],
        "drop_codes_sha256": p2.sha(root / "mask_ids.npy"), "seed": 11,
        "poll": list(CONDITIONS), "max_epochs": epochs, "class_weights": reference["weights"],
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(device), "torch": torch.__version__,
    })
    ns["set_random_seed"](11)
    history, probs, gates = [], [], []
    best = {"full": (-1., 0), "mean": (-1., 0)}
    start = time.perf_counter()
    with (dest / "epochs.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(("epoch","loss","train_f1","full","no_mri","no_rna","missing_mean","three_mean","seconds"))
        for ep, perm in enumerate(order[:epochs], start=1):
            model.eval()
            for mod in p2.modules(model).values():
                mod.train()
            losses, preds = [], []
            for idx in torch.as_tensor(perm, device=device).split(32):
                opt.zero_grad(set_to_none=True)
                mask = None if drop_masks is None else drop_masks[ep-1, idx]
                prob, _, kl = forward(model, x[idx], y[idx], mask, evidence[idx], kind, use_evidence)
                loss = loss_fn(prob, y_train[idx])
                if kl is not None:
                    loss = loss + 0.01 * kl
                loss.backward()
                opt.step()
                losses.append(loss.detach())
                preds.append(prob.detach().argmax(1))
            loss = torch.stack(losses).mean().item()
            assert np.isfinite(loss)
            tf = f1_score(y_train.cpu().numpy()[perm], torch.cat(preds).cpu().numpy(), average="macro")
            scores, vp, vw = validate(model, valid, kind, use_evidence)
            probs.append(vp)
            gates.append(vw)
            history.append(scores)
            for key, value in (("full", scores[0]), ("mean", scores.mean())):
                if value > best[key][0]:
                    best[key] = (value, ep)
                    torch.save(model.state_dict(), dest / f"best_{key}.pth")
            wr.writerow((ep, loss, tf, *scores, scores[1:].mean(), scores.mean(), time.perf_counter()-start))
            f.flush()
            if ep % 25 == 0:
                print(arm, ep, "best", best, "elapsed", round(time.perf_counter()-start, 1), flush=True)
    np.savez_compressed(dest / "val_epochs.npz", y=y_val, prob=probs, gates=gates, conditions=CONDITIONS)
    result = {}
    for key, (_, ep) in best.items():
        model.load_state_dict(torch.load(dest / f"best_{key}.pth", weights_only=True))
        assert p2.frozen_hash(model) == reference["frozen"]
        scores, vp, vw = validate(model, valid, kind, use_evidence)
        np.testing.assert_array_equal(vp, probs[ep-1])
        np.testing.assert_array_equal(vw, gates[ep-1])
        window = np.asarray(history)[max(0,ep-5):ep+4]
        result[key] = {
            "epoch": ep, "f1": scores.tolist(), "neighbor_mean_f1": window.mean(0).tolist(),
            "missing_mean": float(scores[1:].mean()), "three_mean": float(scores.mean()),
            "details": [p2.report(y_val, p) for p in vp],
        }
    p2.save(dest / "result.json", {"validation": result, "elapsed": time.perf_counter()-start})
    print(arm, {key:(val["epoch"],val["f1"]) for key,val in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or not 1 <= args.epochs <= 250:
        parser.error("tag must be a folder name and epochs must be 1..250")
    root = P25 / "runs" / args.tag
    if any((root / arm).exists() for arm in args.arms):
        parser.error("an arm output already exists in this tag")
    torch.set_num_threads(1)
    ns = p2.load_cells()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = P2 / "frozen_agent11"
    reference = json.loads((ref/"meta.json").read_text())
    assert p2.sha(ref/"orders.npy") == reference["orders_sha256"]
    orders = np.load(ref/"orders.npy")
    drop_codes = np.random.default_rng(MODALITY_SEED).choice(
        3, size=orders.shape, p=(0.6,0.2,0.2)).astype(np.uint8)
    root.mkdir(parents=True, exist_ok=True)
    if (root/"mask_ids.npy").exists():
        np.testing.assert_array_equal(np.load(root/"mask_ids.npy"), drop_codes)
    else:
        np.save(root / "mask_ids.npy", drop_codes)
    p2.save(root / "mask_protocol.json", {"seed": MODALITY_SEED, "index": "original train row",
        "codes": ["full","no_rna","no_mri"], "probability": [0.6,0.2,0.2],
        "counts": np.bincount(drop_codes.flatten(), minlength=3).tolist()})
    cache = []
    for arm in args.arms:
        run(arm, ns, ns["device"], cache, reference, orders, drop_codes, root, args.epochs)


if __name__ == "__main__":
    main()
