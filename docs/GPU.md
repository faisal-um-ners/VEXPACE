# Optional GPU backend (NVIDIA, numba.cuda)

VEXPACE runs on the CPU by default, on macOS, Linux and Windows, exactly as before.
On a machine with an NVIDIA GPU you can opt in to a GPU backend. It runs the
same algorithms, in float64, on the same `.pic.json` files and writes the same
outputs. Nothing in a model file selects the backend, so a project runs
unchanged on either.

## Choosing the backend

```bash
python -m picstudio run model.pic.json                  # CPU (default)
python -m picstudio run model.pic.json --backend gpu    # GPU; CPU with a warning if no GPU is usable
python -m picstudio run model.pic.json --backend auto   # GPU when usable, otherwise CPU, silently
VEXPACE_BACKEND=auto python -m picstudio gui            # the same switch for the GUI and scripts
python -m picstudio info                                # reports whether a GPU is usable
```

`Simulation(model, backend="gpu")` does the same from Python. Set
`VEXPACE_GPU_STRICT=1` to make an unusable GPU an error instead of a fallback.
With MPI, ranks share the GPUs round-robin.

## What runs where

| Part | GPU backend |
|---|---|
| Particle field gathering (momentum- and energy-conserving), ES and EM, 1D and 2D | GPU |
| Particle push: Boris, Vay, Higuera-Cary; ZY and RZ | GPU (the pusher source is compiled unchanged for the device) |
| ES charge deposit, EM Esirkepov current deposit | GPU (atomic adds) |
| 2D Yee B/E updates, absorbers, dielectrics, macroscopic H, periodic seams, nodal fields | GPU, fields kept on the device between updates |
| Time-domain surface impedance (SIBC) recursion | GPU, pole histories kept on the device |
| Poisson solve (pre-factorized scikit-fem/SuperLU), local P1 mesh | CPU (unchanged) |
| Particle boundaries, absorption, emission, sources, circuit clamp, diagnostics, output, MPI | CPU (unchanged) |
| 1D Yee fields | CPU (a few thousand cells; a GPU gives nothing) |

The Yee fields have a host copy that every CPU-side component reads and writes
as before; an array is copied between host and device only when the other
side changed it. Each step the particles go to the GPU once for gather + push
and once for the current deposit; the deposited current and J stay on the GPU
(non-periodic, single-process runs), and static gathered fields are re-sent only
when they change.

numba prints "Grid size N will likely result in GPU under-utilization" when a
kernel has few particles (e.g. while a beam is still being injected). It is a
performance hint, not an error; VEXPACE hides it (set `VEXPACE_GPU_WARNINGS=1`
to see it).

## Same physics, round-off differences

The GPU kernels are line-for-line ports of the CPU kernels. Results agree to
round-off, not bit for bit:

* deposits sum particle contributions with atomic adds, in a different order
  from the CPU's per-thread buffers, so a GPU run is also not bit-reproducible
  from run to run;
* the CPU kernels are compiled with `fastmath`, and the GPU uses fused
  multiply-adds.

The CPU code already has this property: a serial run and a threaded run
differ at the same level, about 1e-8 to 1e-7 relative after a few steps of a
quasi-neutral plasma. In a physically unstable run (beam-wave growth,
oscillator start-up) round-off grows exponentially on any backend, so compare
late times statistically: spectra, saturated power, currents.

Check this on your own models and GPU:

```bash
python benchmarks/gpu_validate.py examples/spr_planar_copper_sibc_10um.pic.json --steps 500 --reference
python -m pytest -q tests/test_gpu_backend.py               # each GPU kernel against its CPU twin
NUMBA_ENABLE_CUDASIM=1 python -m pytest -q tests/test_gpu_backend.py   # same, without a GPU (slow)
```

## Installing CUDA support

The CPU install is unchanged. Add `numba-cuda` with a CUDA toolkit that
supports your card. Use a separate conda environment if another package
(e.g. TensorFlow in a `tfgpu` env) pins a different CUDA.

| GPU | Compute capability | Toolkit | Install |
|---|---|---|---|
| GTX 10xx (Pascal, e.g. GTX 1070), GTX 9xx (Maxwell), Volta | 5.0 to 7.0 | CUDA 12 (CUDA 13 dropped these) | `conda install -c conda-forge numba-cuda "cuda-version=12"` or `pip install "numba-cuda[cu12]"` |
| RTX 20xx and newer, A100/H100, RTX 40xx/50xx | 7.5 and up | CUDA 12 or 13 | the line above, or `cuda-version=13` / `numba-cuda[cu13]` |

`pip install -e ".[gpu]"` installs the CUDA 12 variant, which covers both rows.
A recent NVIDIA driver is needed (the driver must be at least as new as the
toolkit). Older Numba releases (before 0.61) shipped `numba.cuda` built in; that
also works.

## What speed-up to expect

* **float64 on consumer cards.** VEXPACE stays in float64 on the GPU. GeForce
  cards run float64 at 1/32 (GTX 10xx) or 1/64 (RTX) of their float32 rate.
  The particle and Yee kernels are mostly limited by memory bandwidth rather
  than arithmetic, so they still run well, but the gain is smaller than on a
  data-centre GPU (V100, A100, H100) with full-rate float64.
* **Particle counts.** Particles are copied to the GPU and back every step,
  because emission, boundaries and diagnostics work on them on the CPU. The GPU
  pays off with many particles (around 1e5 and up per species) and large 2D
  meshes. Small 1D runs are usually faster on the CPU.
* **ES runs.** The Poisson back-substitution stays on the CPU, so the gain for
  ES runs comes from the particle work only.

`benchmarks/gpu_validate.py` prints CPU vs GPU time per step and the split
into push, deposit, field, emission and diagnostics, so you can decide per
model.
