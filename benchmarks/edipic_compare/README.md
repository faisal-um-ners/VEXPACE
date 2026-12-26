# VEXPACE vs EDIPIC: secondary electron emission

Reference data for benchmarks 35, 38 and 40 (`benchmarks/bench_see.py`) come from EDIPIC 1D
([github.com/PrincetonUniversity/EDIPIC](https://github.com/PrincetonUniversity/EDIPIC), GPL-3, by
D. Sydorenko). EDIPIC is not part of VEXPACE; only the numbers it produced are stored here:

- `reference/edipic_see_coefficients.csv`: EDIPIC's yield functions (`Coeff_SEE_Elastic`,
  `Coeff_SEE_Inelastic`, `Coeff_SEE_True`) at 0, 45 and 70 degrees, 0-2000 eV, with VEXPACE's default
  Vaughan parameters.
- `reference/edipic_see_sheath.json`: four EDIPIC runs of the sheath problem of benchmark 38 (probe
  potentials, wall fluxes, emission yields, potential profiles), each with 8 random seeds (20 at
  gamma = 0.75).
- `reference/edipic_see_multipactor.json`: the electron number of the two-plate multipactor of benchmark 40,
  7 cases with 4 random seeds each.

The benchmarks read these files, so they run without EDIPIC.

## Regenerating the data

Build EDIPIC 1D with gfortran and Open MPI (tested with gfortran 13 and Open MPI 4.1). Newer gfortran needs
three flags for the old source, and `parCheckpoint.f90` declares `length_of_string` after using it as a
length; declare the integer first:

```sh
git clone https://github.com/PrincetonUniversity/EDIPIC.git && cd EDIPIC/src
# in parCheckpoint.f90 put "integer length_of_string" before "character*(length_of_string) ..."
# (three places: two interface blocks and the function itself)
gcc -O2 -c WELL19937a_new.c
F="mpif90 -O2 -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w"
$F -c parModules.f90 && $F -c parRandomNumberInterface.f90
$F -o edipic1d.out parModules.f90 parRandomNumberInterface.f90 \
   $(ls par*f90 | grep -v "parModules\|parRandomNumber") WELL19937a_new.o
```

EDIPIC writes its yield functions only at normal incidence (`dim_seecoef_vs_energy.dat`). For the angle
table add, in `INITIATE_SE_EMISSION` (`parSEEmission.f90`) just before the existing
`OPEN (40, FILE = 'dim_seecoef_vs_energy.dat')`, a loop that writes the same three functions at 0, 45
and 70 degrees to `dim_seecoef_vs_energy_angles.dat`
(columns: angle in degrees, energy in eV, elastic, inelastic, true, total), and declare `INTEGER k_ang`:

```fortran
     OPEN (41, FILE = 'dim_seecoef_vs_energy_angles.dat')
     DO k_ang = 0, 2
        angle_deg = 0.0_8
        IF (k_ang.EQ.1) angle_deg = 45.0_8
        IF (k_ang.EQ.2) angle_deg = 70.0_8
        angle_rad = angle_deg * 3.141592653_8 / 180.0_8
        DO j = 0, 2000
           energy = 0.5_8 * DBLE(j) * N_box_vel**2 / T_e_eV
           WRITE (41, '(6(2x,es14.7))') angle_deg, DBLE(j), Coeff_SEE_Elastic(energy, angle_rad), &
                & Coeff_SEE_Inelastic(energy, angle_rad), Coeff_SEE_True(energy, angle_rad), &
                & Coeff_SEE_Elastic(energy, angle_rad) + Coeff_SEE_Inelastic(energy, angle_rad) + Coeff_SEE_True(energy, angle_rad)
        END DO
     END DO
     CLOSE (41, STATUS = 'KEEP')
```

The multipactor needs an RF voltage and the electron number, which stock EDIPIC does not offer as inputs. In
`U_ext_vst` (end of `parFieldCalcProc.f90`) declare

```fortran
  REAL(8), SAVE :: U_rf_file = 0.0_8, f_rf_file = 0.0_8
  LOGICAL, SAVE :: first = .TRUE.
  LOGICAL found
```

and put, after `U_ext_vst = U_ext`,

```fortran
  IF (first) THEN
     first = .FALSE.
     INQUIRE (FILE = 'rf.dat', EXIST = found)
     IF (found) THEN
        OPEN (77, FILE = 'rf.dat'); READ (77, *) U_rf_file, f_rf_file; CLOSE (77)
     END IF
  END IF
  U_ext_vst = U_ext + (U_rf_file / U_scl_V) * SIN(6.283185307179586_8 * t_s * f_rf_file)
```

In `parDiagNoGraph.f90`, just before the second `IF (N_of_probes.GT.0) THEN` block that appends to
`dim_Ne_vst.dat` (comment "VALUES IN PROBES"), add

```fortran
  OPEN (78, FILE='npart.dat', POSITION='APPEND'); WRITE (78,*) time_ns, N_part(1); CLOSE (78)
```

Without an `rf.dat` file in the run folder the voltage is unchanged.

Then

```sh
export EDIPIC_SRC=/path/to/EDIPIC EDIPIC_EXE=/path/to/EDIPIC/src/edipic1d.out EDIPIC_NP=2
python benchmarks/edipic_compare/run_edipic_see.py yields sheath multipactor     # 1 to 2 hours
```

`run_edipic_see.py` copies EDIPIC's own example input files into `benchmarks/edipic_compare/work/`, edits
them (`edipic_io.py` writes each value in the fixed Fortran field its description line shows) and runs
EDIPIC with `mpirun` (EDIPIC needs at least 2 processes).

## The sheath problem (benchmark 38)

Hydrogen plasma, n = 1e16 m^-3, Te = 20 eV, Ti = 2 eV, 200 macro-particles per cell, between a floating
left boundary with specular reflection (EDIPIC "plasma source" with specular refluxing: zero field, a
symmetry plane) and a grounded absorbing right wall that emits true secondaries with a constant yield
gamma (EDIPIC constant model, T = 1 eV). EDIPIC chooses the mesh (5 cells per Debye length, 42 Debye
lengths, 1.993 cm) and the time step (3.545 ps); VEXPACE uses the same. Collisionless, no magnetic field,
300 ns.
