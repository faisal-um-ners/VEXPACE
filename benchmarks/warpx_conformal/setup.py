"""Physical setups shared by both sides of the conformal-wall comparison (numbers only)."""
import numpy as np

c, e, me = 299792458.0, 1.602176634e-19, 9.1093837015e-31

# pulse: a tilted elliptical cavity with an off-centre round rod, lossless; no exact solution exists.
HALF = 1.13e-3
A, B, TILT = 1.05e-3, 0.75e-3, np.radians(27.0)
ROD = (0.31e-3, -0.12e-3, 0.21e-3)                      # z, y, radius
PULSE = (-0.45e-3, -0.1e-3, 0.15e-3)                    # Gaussian B2 at t = 0: z, y, width
PROBE = (0.60e-3, 0.36e-3)
PULSE_TIME = 4e-11

# beam: an electron slab drifts onto a grounded round rod in a grounded box
BOX = 4e-3
CYL = (2.013e-3, 1.987e-3, 0.83e-3)
SLAB = (0.2e-3, 0.9e-3, 0.5e-3, 3.5e-3)                 # z0, z1, y0, y1
DENSITY, UZ = 1e18, 0.3 * c
BEAM_PROBE = (1.0e-3, 3.2e-3)
BEAM_TIME = 2.4e-11
CFL = 0.5


def time_step(h):
    return CFL * h / (c * np.sqrt(2))


def fine_probe(field, z, y, z0, y0, h):
    """Bilinear value at (z, y) of a cell-centred field."""
    p, q = (z - z0) / h - .5, (y - y0) / h - .5
    i, j = int(np.floor(p)), int(np.floor(q))
    p, q = p - i, q - j
    return ((1 - p) * (1 - q) * field[i, j] + p * (1 - q) * field[i + 1, j]
            + (1 - p) * q * field[i, j + 1] + p * q * field[i + 1, j + 1])
