"""Time P2 inference under identical conditions on a local replay."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "p2"))
import train_agent as p2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--scope", choices=("cached", "raw"), default="cached")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        parser.error("steps must be positive and warmup must be nonnegative")
    ns = p2.load_cells()
    device = torch.device(ns["device"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    with torch.inference_mode():
        for arm in ("orig", "fixed", "agent"):
            model = p2.build(ns, arm, device)
            path = p2.P2 / f"frozen_{arm}11" / "best.pth"
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            validation = p2.cohort("val", ns, device)
            for size in (1, 32):
                batch = tuple(value[:size] for value in validation)
                cached = p2.encode(model, batch)[:2] if args.scope == "cached" else None
                samples = []
                for index in range(args.steps + args.warmup):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    features = cached if cached is not None else p2.encode(model, batch, serial=False)[:2]
                    p2.forward(model, *features)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if index >= args.warmup:
                        samples.append(time.perf_counter() - start)
                median = statistics.median(samples)
                p95 = sorted(samples)[(95 * len(samples) + 99) // 100 - 1]
                rows.append(dict(arm=arm, scope=args.scope, batch=size, steps=args.steps,
                                 warmup=args.warmup, dtype=str(next(model.parameters()).dtype),
                                 device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                                 p50_ms=1000 * median, p95_ms=1000 * p95,
                                 subjects_per_second=size / statistics.mean(samples),
                                 params=sum(p.numel() for p in model.parameters())))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

