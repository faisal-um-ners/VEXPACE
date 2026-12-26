# Third-party notices

## Cross-section data for PIC-MCC (`picstudio/mcc/gases/`)

- `Ar/`, `He/`: copied unchanged from the WarpX data repository
  (https://github.com/BLAST-WarpX/warpx-data, `MCC_cross_sections/Ar` and `/He`); original sources are listed in
  `Ar/README.md` (Zatsarinny & Bartschat 2004; Yamabe, Buckman & Phelps 1983; Biagi MagBoltz; Phelps 1994).
- `Ne/`, `N2/`: converted from LXCat (www.lxcat.net) Biagi-v7.1 and IST-Lisbon databases and from the
  published ion-neutral data of Piscitelli et al. (2003) and Phelps (1991). The original files are in
  `sources/`. LXCat asks users to cite the databases and LXCat itself; see `gases/README.md`.

### License of the WarpX tables

The Ar and He tables come from the WarpX project. Its license, reproduced below, and the U.S. Government
rights and non-endorsement notice in `third_party/warpx/NOTICE.txt` are kept for them. VEXPACE is
independently maintained and is not endorsed by WarpX's developers or institutions.

The solver of VEXPACE (particle push, field gathering, charge and current deposition, current filter) is
written from the published equations cited in `picstudio/particles/kernels.py` and `docs/THEORY.md`.
WarpX and EDIPIC are used as benchmark references; their code is not part of VEXPACE.

WarpX is distributed under the following license:

```
WarpX Copyright (c) 2018, The Regents of the University of California,
through Lawrence Berkeley National Laboratory, and Lawrence Livermore National
Security, LLC, for the operation of Lawrence Livermore National Laboratory
(subject to receipt of any required approvals from the U.S. Dept. of Energy).
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

(1) Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

(2) Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

(3) Neither the name of the University of California,
Lawrence Berkeley National Laboratory, Lawrence Livermore National Security,
Lawrence Livermore National Laboratory, U.S. Dept. of Energy nor the names of
its contributors may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches,
or upgrades to the features, functionality or performance of the source
code ("Enhancements") to anyone; however, if you choose to make your
Enhancements available either publicly, or directly to Lawrence Berkeley
National Laboratory, without imposing a separate written license agreement
for such Enhancements, then you hereby grant the following license: a
non-exclusive, royalty-free perpetual license to install, use, modify,
prepare derivative works, incorporate into other computer software,
distribute, and sublicense such enhancements or derivative works thereof,
in binary and source code form.
```

## Python dependencies

VEXPACE uses NumPy, SciPy, scikit-fem, Numba, Matplotlib and (optionally) PySide6 and mpi4py, each under
its own license. They are installed separately and are not redistributed with VEXPACE.


## PASCHEN-1D-GUI Studio figure exporter

The figure export dialog and its supporting modules under
`picstudio/gui/figure_export/` are adapted from PASCHEN-1D-GUI Studio by
Md Arifuzzaman Faisal, commit `ced9e63f38abaaf591e85998f2e6d26eb1f36a63`.
Source: https://github.com/faisal-um-ners/PASCHEN-1D-GUI/tree/ced9e63f38abaaf591e85998f2e6d26eb1f36a63/studio/paschen_studio

These modules retain their Creative Commons Attribution-NonCommercial 4.0
International license. The full license and adaptation notice are included
in `picstudio/gui/figure_export/LICENSE.txt` and `NOTICE.md`. VEXPACE's
personal/internal-use license does not relicense these upstream modules.
