# Coaxial multipactor reference: Iqbal, Mashrafi & Zhang (2026)

Data and tools for benchmark 39 (`benchmarks/bench_see_coax.py`), which reproduces Fig. 2(a) and 2(b) of

> A. Iqbal, M. Mashrafi and P. Zhang, "Multipactor in dielectric-loaded coaxial transmission lines,"
> Phys. Plasmas **33**, 123508 (2026). doi:10.1063/5.0355575 (CC BY-NC 4.0)

- `reference/iqbal2026_fig2_lower_threshold.json`: the lowest susceptible voltage (and highest) of each of
  the 20 f·d columns of Fig. 2(a) (PEC–PEC, 2 mm < r < 3 mm) and Fig. 2(b) (plus an ε_r = 4.6 annulus at
  3–4.5 mm), read from the figure on the paper's 50-point voltage grid (20–2500 V rms) by
  `digitize_fig2.py`. The reading is good to one grid step (10 % in voltage). The paper itself is not
  included; to repeat the reading, extract the figure with `pdfimages -f 5 -l 5 -png article.pdf fig` and
  run `python digitize_fig2.py fig-000.png`.
- `sheet_model.py`: an independent implementation of the paper's multi-sheet Monte Carlo model (Sec. II:
  quasi-static coaxial field, revised Vaughan yield, planar cosine emission with E0m = 2 eV, weighted
  sheets, growth per RF period over periods 1–10), without space charge, with optional centrifugal term.
  Benchmark 39 checks VEXPACE's PIC thresholds against it within 2 %.
