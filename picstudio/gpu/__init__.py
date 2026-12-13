"""Optional NVIDIA GPU backend (numba.cuda).

The GPU backend runs the same algorithms as the CPU code, in float64, on the
same model files, and writes the same outputs.  It is off by default and is
chosen with

    python -m picstudio run model.pic.json --backend gpu      (or auto)
    VEXPACE_BACKEND=gpu python -m picstudio run model.pic.json   (also for the GUI)

``auto`` uses the GPU when one is usable and otherwise the CPU.  ``gpu`` also
falls back to the CPU, with a warning in the run log, when no usable GPU or
CUDA toolkit is found, so a model never fails to run because of the backend.
Set ``VEXPACE_GPU_STRICT=1`` to make a missing GPU an error instead.

What runs on the GPU
    * particle field gathering (momentum- and energy-conserving, ES and EM)
    * particle push (Boris, Vay, Higuera-Cary; Cartesian and RZ)
    * charge deposit (ES) and Esirkepov current deposit (EM)
    * the 2D Yee B and E updates, nodal averaging, macroscopic H, periodic seams
    * the time-domain surface-impedance (SIBC) recursion
What stays on the CPU (unchanged)
    * the pre-factorized sparse Poisson solve (scikit-fem / SuperLU), the
      local P1 mesh solver, particle boundaries/absorption, emission,
      diagnostics and output, MPI reductions, 1D Yee fields.
Particle arrays and the Yee fields keep a host copy that the rest of the code
reads and writes exactly as before; see ``picstudio.gpu.fdtd`` for how the
Yee fields stay on the device between updates.
"""
from __future__ import annotations

import os
import warnings

_STATE = {}


def quiet():
    """Silence numba's "grid size N ... low occupancy" hint.

    It fires whenever a kernel has few particles to work on (e.g. while a beam is
    still being injected); it is advice, not an error, and says nothing about the
    results.  VEXPACE_GPU_WARNINGS=1 keeps it."""
    if os.environ.get("VEXPACE_GPU_WARNINGS") == "1":
        return
    try:
        from numba.core.errors import NumbaPerformanceWarning
        warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
    except Exception:  # noqa: BLE001
        pass


def requested(backend=None):
    """The backend asked for: argument, else $VEXPACE_BACKEND, else 'cpu'."""
    b = (backend or os.environ.get("VEXPACE_BACKEND", "") or "cpu").strip().lower()
    if b not in ("cpu", "gpu", "auto"):
        raise ValueError(f"Unknown backend {b!r}: use cpu, gpu or auto")
    return b


def probe():
    """(ok, message): whether numba.cuda can compile and run a float64 kernel here."""
    if "probe" in _STATE:
        return _STATE["probe"]
    try:
        from numba import cuda
        quiet()
        if not cuda.is_available():
            res = (False, "numba.cuda reports no usable CUDA GPU/driver")
        else:
            import numpy as np

            from ._probe import count
            a = cuda.to_device(np.zeros(4))
            count[1, 4](a)
            if a.copy_to_host()[0] != 4.0:
                res = (False, "test kernel returned a wrong result")
            else:
                res = (True, describe())
    except Exception as exc:  # noqa: BLE001 - any CUDA/toolkit failure means "use CPU"
        res = (False, f"{type(exc).__name__}: {exc}")
    _STATE["probe"] = res
    return res


def describe():
    from numba import cuda
    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        return "numba CUDA simulator (testing only, very slow)"
    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    cc = "%d.%d" % dev.compute_capability
    return f"{name} (compute capability {cc})"


def select(backend=None, rank=0, log=print):
    """Return a :class:`~picstudio.gpu.backend.GPUBackend`, or None for the CPU."""
    want = requested(backend)
    if want == "cpu":
        return None
    try:
        from numba import cuda
        if cuda.is_available() and len(cuda.gpus) > 1:
            cuda.select_device(rank % len(cuda.gpus))   # MPI ranks share the GPUs round-robin
    except Exception:  # noqa: BLE001
        pass
    ok, msg = probe()
    if not ok:
        if os.environ.get("VEXPACE_GPU_STRICT", "") == "1":
            raise RuntimeError(f"GPU backend requested but unavailable: {msg}")
        if want == "gpu":
            log(f"WARNING: GPU backend requested but unavailable ({msg}); running on the CPU.")
        return None
    from .backend import GPUBackend
    log(f"Backend: GPU, {msg} (float64)")
    return GPUBackend()
