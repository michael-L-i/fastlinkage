"""Compare two fastlinkage checkouts on one machine, with tree equality checks."""

import argparse
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def load_checkout(root, name):
    path = root / "src" / "fastlinkage" / "__init__.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return module.linkage, revision


def blobs(n, d):
    # Matches the synthetic input in notebooks/cuda_check.ipynb.
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(200, d)) * 4
    return centers[rng.integers(0, 200, n)] + rng.normal(size=(n, d))


def cases(embeddings):
    for n, d in ((20_000, 32), (100_000, 32), (100_000, 384)):
        methods = ("ward", "average_cosine", "average_sqeuclidean") if n == 20_000 else ("ward", "average_cosine")
        yield "blobs", blobs(n, d), methods
    if embeddings is not None:
        X = np.load(embeddings, mmap_mode="r")
        for n in (20_000, 120_000):
            yield "agnews384", X[:n], ("average_cosine", "ward")


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def hardware(device):
    if device == "cuda":
        return torch.cuda.get_device_name()
    if device == "mps":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or (args.threads is not None and args.threads < 1):
        parser.error("repeats and threads must be positive")
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    linkages, revisions = zip(*(load_checkout(path, f"_fastlinkage_{i}")
                                for i, path in enumerate((args.baseline, args.candidate))), strict=True)
    device = args.device
    out = {"baseline": revisions[0], "candidate": revisions[1], "device": device, "hardware": hardware(device),
           "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
           "threads": torch.get_num_threads(), "repeats": args.repeats, "rows": []}
    warmup = blobs(3000, 32)
    for linkage in linkages:
        linkage(warmup, "ward", device=device)
    for data, X, methods in cases(args.embeddings):
        for method in methods:
            times = ([], [])
            for repeat in range(args.repeats):
                trees = [None, None]
                for i in (repeat % 2, 1 - repeat % 2):
                    synchronize(device)
                    start = time.perf_counter()
                    trees[i] = linkages[i](X, method, device=device)
                    synchronize(device)
                    times[i].append(time.perf_counter() - start)
                np.testing.assert_array_equal(trees[0][:, [0, 1, 3]], trees[1][:, [0, 1, 3]])
                np.testing.assert_allclose(trees[0][:, 2], trees[1][:, 2], rtol=1e-12, atol=1e-14)
            baseline_s, candidate_s = map(statistics.median, times)
            row = {"data": data, "n": len(X), "d": X.shape[1], "method": method,
                   "baseline_s": round(baseline_s, 3), "candidate_s": round(candidate_s, 3),
                   "speedup": round(baseline_s / candidate_s, 2)}
            out["rows"].append(row)
            print(row, flush=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
