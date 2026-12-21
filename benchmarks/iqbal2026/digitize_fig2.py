"""Read the lower multipactor threshold of Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508 (2026),
Fig. 2(a) (PEC-PEC coax, 2 mm < r < 3 mm) and Fig. 2(b) (plus an eps_r = 4.6 annulus at 3-4.5 mm),
from the figure's raster (the 1000 x 832 px image on page 5 of the article, extracted with
``pdfimages -f 5 -l 5 -png article.pdf fig``).

The charts sample 20 values of f*d (0.8-6 GHz mm) and 50 values of V_rf,rms (20-2500 V), both on
logarithmic grids (Sec. II F of the paper); every susceptible point is a coloured marker.  For each
f*d column the lowest marker centre is located (lowest coloured pixel minus the marker radius) and
snapped to the nearest grid voltage.  The reading is good to about one grid step (10 % in V).
Axes are calibrated on the grid lines: x = 202.5 px + 356 px * log10(fd), y = 215.5 px - 152 px *
log10(V / 100 V) in panel (a); panel (b) is shifted by 393 px in x.

    python digitize_fig2.py fig-000.png  ->  reference/iqbal2026_fig2_lower_threshold.json
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FD = np.geomspace(0.8, 6.0, 20)
V = np.geomspace(20.0, 2500.0, 50)
PANELS = {"a": dict(xoff=0.0, eps_r=None), "b": dict(xoff=393.0, eps_r=4.6)}
X0, XDEC, Y0, YDEC, RADIUS = 202.5, 356.0, 215.5, 152.0, 5.0


def read(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    R, B = im[..., 0], im[..., 2]
    col = (R > 110) & (B < 100) & (R - B > 70)          # the red-yellow markers
    out = {}
    for name, p in PANELS.items():
        low, high = [], []
        for f in FD:
            x = int(round(X0 + p["xoff"] + XDEC * np.log10(f)))
            ys = np.flatnonzero(col[:372, x - 2:x + 3].any(1))
            if len(ys) == 0:
                low.append(None)
                high.append(None)
                continue
            vlo = 100.0 * 10 ** ((Y0 - (ys.max() - RADIUS)) / YDEC)
            vhi = 100.0 * 10 ** ((Y0 - (ys.min() + RADIUS)) / YDEC)
            low.append(float(V[np.argmin(np.abs(np.log(V / vlo)))]))
            high.append(float(V[np.argmin(np.abs(np.log(V / vhi)))]))
        out[name] = dict(eps_r=p["eps_r"], fd_GHz_mm=FD.tolist(), V_lower_rms=low, V_upper_rms=high)
    return out


if __name__ == "__main__":
    res = read(sys.argv[1])
    res["source"] = ("Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508 (2026), Fig. 2(a,b); read from the "
                     "figure raster by digitize_fig2.py (one-grid-step, 10 % reading accuracy)")
    os.makedirs(os.path.join(HERE, "reference"), exist_ok=True)
    with open(os.path.join(HERE, "reference", "iqbal2026_fig2_lower_threshold.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for k in "ab":
        print(k, [None if v is None else round(v, 1) for v in res[k]["V_lower_rms"]])
        print("  upper", [None if v is None else round(v) for v in res[k]["V_upper_rms"]])
