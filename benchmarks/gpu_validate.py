"""Compare the GPU backend against the CPU on real models: accuracy and speed.

    python benchmarks/gpu_validate.py examples/spr_planar_copper_sibc_10um.pic.json --steps 500
    python benchmarks/gpu_validate.py examples/*.pic.json --steps 200 --reference

For each model it runs the same number of steps on the CPU and on the GPU (no
output files are written) and prints

* the largest relative difference of the nodal fields (E, B), of the particle
  positions and momenta, and of every history column,
* with --reference, the same differences between two CPU runs that differ only
  in their thread count (serial vs threaded), which is the round-off scale that
  the CPU code itself already has,
* wall time per step and the CPU/GPU timer breakdown (push, deposit, field, ...).

GPU and CPU agree to round-off, not bit for bit: atomic deposits and fused
multiply-adds change the order of floating-point operations.  In chaotic or
unstable runs (beam-wave growth, multipacting) round-off grows with time on any
backend, so compare early steps for exactness and late steps statistically.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from picstudio.core.simulation import Simulation  # noqa: E402
from picstudio.model import model as M  # noqa: E402


def run(path, steps, backend, mode="threads", threads=0):
    m = M.load(path)
    m["simulation"]["n_steps"] = str(steps)
    m["parallel"]["mode"] = mode
    m["parallel"]["threads"] = threads
    sim = Simulation(m, write_output=False, log=lambda *_: None, backend=backend)
    if backend != "cpu" and sim.gpu is None:
        raise SystemExit("GPU backend unavailable; see `python -m picstudio info`")
    hist = []
    sim.step()                                   # first step includes CUDA/numba compilation
    hist.append(sim.history_row())
    t0 = time.perf_counter()
    for _ in range(steps - 1):
        sim.step()
        hist.append(sim.history_row())
    wall = (time.perf_counter() - t0) / max(1, steps - 1)
    parts = {sp.name: np.array([sp.z, sp.y, sp.u0, sp.u1, sp.u2]) for sp in sim.species}
    return {"F": sim.F.copy(), "parts": parts, "hist": np.array(hist, dtype=float),
            "cols": sim.history_columns(), "wall": wall, "timers": dict(sim.timers)}


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    s = np.abs(b).max() if b.size else 0.0
    return float(np.abs(a - b).max() / s) if s > 0 else float(np.abs(a - b).max() if a.size else 0.0)


def compare(a, b):
    out = {"fields": rel(a["F"], b["F"])}
    for name in b["parts"]:
        pa, pb = a["parts"][name], b["parts"][name]
        out[f"particles[{name}]"] = rel(pa, pb) if pa.shape == pb.shape else \
            f"count differs: {pa.shape[1]} vs {pb.shape[1]}"
    hc = [rel(a["hist"][:, k], b["hist"][:, k]) for k in range(b["hist"].shape[1])]
    k = int(np.argmax(hc)) if hc else 0
    out["history (worst column)"] = f"{hc[k]:.2e} ({b['cols'][k]})" if hc else "-"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--reference", action="store_true", help="also compare CPU serial vs CPU threaded")
    a = p.parse_args(argv)
    from picstudio import gpu
    ok, msg = gpu.probe()
    print(f"GPU: {msg}")
    if not ok:
        return 1
    for path in a.models:
        print(f"\n=== {os.path.basename(path)}  ({a.steps} steps)")
        cpu = run(path, a.steps, "cpu")
        dev = run(path, a.steps, "gpu")
        for k, v in compare(dev, cpu).items():
            print(f"  GPU vs CPU  {k:28s} {v if isinstance(v, str) else f'{v:.2e}'}")
        if a.reference:
            ser = run(path, a.steps, "cpu", mode="serial")
            for k, v in compare(ser, cpu).items():
                print(f"  CPU1 vs CPU {k:28s} {v if isinstance(v, str) else f'{v:.2e}'}")
        print(f"  time/step   CPU {cpu['wall'] * 1e3:9.2f} ms   GPU {dev['wall'] * 1e3:9.2f} ms   "
              f"speed-up {cpu['wall'] / dev['wall']:.2f}x")
        for k in cpu["timers"]:
            print(f"    {k:8s} CPU {cpu['timers'][k]:8.2f} s   GPU {dev['timers'][k]:8.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
