"""Final power of the straight-groove SPR (35 grooves 60 um deep, 50 keV, 1,000 A/m), VEXPACE side.

    python h60_vexpace.py MESH_UM TIME_NS CASE [copper|lossless]

CASE  conformal   conformal walls
      staircase   stair-step walls
      plain       conformal walls without the sharp-corner correction (docs/THEORY.md section 5)
      cut         plain, and half a cell cut off the bottom corners of every groove, as in WarpX
      cutall      cut, and the inner corners beside the cathode and the collector as well

The history goes to work/h60_...; add it to the table with h60_compare.py.
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from picstudio.core.simulation import Simulation  # noqa: E402
from picstudio.fields import metal_corners  # noqa: E402
from picstudio.model import model as M  # noqa: E402

Z0, Z1, Y0, Y1 = -630, 5370, -40, 1560      # um; the example file has 5 mm of vacuum and 2 mm longer ends


def deck(h, time_ns, case, metal="copper"):
    m = M.load(os.path.join(ROOT, "examples", "SPR_planar_35-cavity_5p8e7_h60um_10mm_5mmvac.pic.json"))
    m["parameters"].update(beam_current="1000", vacuum_height="1500e-6", z_left="-630e-6", exit_length="930e-6")
    m["domain"].update(nz=str(round((Z1 - Z0) / h)), ny=str(round((Y1 - Y0) / h)))
    m["simulation"].update(wall_treatment="staircase" if case == "staircase" else "conformal", t_end=f"{time_ns}e-9",
                           dt=repr(2.0175e-15 * h))
    if metal == "lossless":
        for o in m["objects"]:
            o["material"] = "conductor"
        m["boundaries"]["y_min"]["field"] = "conductor"
    if case.startswith("cut"):
        inner = [(300 + 120 * k + w, 0, s, 1) for k in range(35) for w, s in ((0, 1), (60, -1))]
        if case == "cutall":
            inner += [(z, y, s, q) for z, s in ((250, 1), (4490, -1)) for y, q in ((60, 1), (100, -1))]
        tooth, pad = next(o for o in m["objects"] if o["name"] == "Tooth 1"), 1e-4
        for n, (z, y, s, q) in enumerate(inner):
            p = [(z - s * pad, y - q * pad), (z + s * h, y - q * pad), (z + s * h, y), (z, y + q * h),
                 (z - s * pad, y + q * h)]
            m["objects"].append(dict(copy.deepcopy(tooth), name=f"Cut {n}", shape="polygon",
                                     points="; ".join(f"{a * 1e-6:.16g},{b * 1e-6:.16g}" for a, b in p)))
    m["diagnostics"].update(history_every=str(round(40 / h)), field_every="1000000", particle_every="1000000",
                            live_every="1000000")
    return m


if __name__ == "__main__":
    h, time_ns, case = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    metal = sys.argv[4] if len(sys.argv) > 4 else "copper"
    if case in ("plain", "cut", "cutall"):
        metal_corners.SHARP = np.inf
    out = os.path.join(HERE, "..", "work", f"h60_{metal}_{case}_{h:g}um")
    Simulation(deck(h, time_ns, case, metal), out_dir=out, backend="cpu").run()
    print("written:", out)
