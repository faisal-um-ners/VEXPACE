"""Audit a saved planar copper SPR case at 10 µm through beam transit."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from picstudio.core.simulation import Simulation
from picstudio.model.model import evaluator, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--staircase-control", action="store_true")
    parser.add_argument("--duration-ps", type=float, default=55.)
    args = parser.parse_args()

    model = load(args.model)
    ev = evaluator(model)
    model["simulation"].update(t_end=str(args.duration_ps*1e-12), conformal_cavity=not args.staircase_control,
                               conformal_grating=not args.staircase_control, conformal_open=not args.staircase_control)
    domain = model["domain"]
    for axis in ("z", "y"):
        width = ev.num(domain[f"{axis}_max"]) - ev.num(domain[f"{axis}_min"])
        count = round(width/10e-6)
        if not np.isclose(width/count, 10e-6, rtol=0, atol=1e-13):
            raise ValueError(f"Saved domain is incompatible with a 10 µm {axis} grid.")
        domain["n" + axis] = str(count)
    for obj in model["objects"]:
        obj["record_current"] = True
    assert len(model["emitters"]) == 1 and model["emitters"][0]["model"] == "beam"
    emitter = "Iemit_" + model["emitters"][0]["name"].replace(" ", "_")
    assert all(model["boundaries"][s]["field"] == "absorbing" for s in ("z_min","z_max","y_max"))
    assert any(o["shape"] == "polygon" and o["material"] == "surface_impedance"
               for o in model["objects"])
    sim = Simulation(model, out_dir=str(args.output), backend="cpu", log=lambda msg: print(msg, flush=True))
    sampled = 0
    max_continuity = 0.
    if not args.staircase_control:
        assert sim.yee.open_conformal, "The simulation did not enter the cut-cell solver."
        deposit_cut = sim.yee.deposit_cut

        def audit_cut(start, end, charge, fz, fy, guard):
            nonlocal sampled, max_continuity
            result = deposit_cut(start,end,charge,fz,fy,guard)
            sampled += 1
            if result["collected"] or sampled%128 == 0:
                residual = defaultdict(float)
                for node,weight in result["start_charge"].items():
                    residual[node] -= weight
                for node,weight in result["end_charge"].items():
                    residual[node] += weight
                for (a,b),flux in result["flux"].items():
                    residual[a] += flux
                    residual[b] -= flux
                max_continuity = max(max_continuity,max(map(abs,residual.values()))/abs(charge))
            return result

        sim.yee.deposit_cut = audit_cut
    if not sim.run():
        raise RuntimeError("The SPR run stopped early.")

    with (args.output / "history.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert sim.step_count == sim.n_steps and sim.t >= args.duration_ps*1e-12
    collector = "I_Right_collection_metal"
    times = np.array([float(row["t"]) for row in rows])
    injection = np.array([float(row[emitter]) for row in rows])
    collection = np.array([float(row[collector]) for row in rows])
    energy = np.array([float(row["W_field"]) for row in rows])
    assert np.isfinite(energy).all() and energy.max() > 0
    np.testing.assert_allclose(injection[1:], -1000, rtol=1e-3)
    all_collection = [col for col in rows[0] if col.startswith("I_")]
    interval = np.diff(times)
    collected = sum(float(np.dot([float(row[col]) for row in rows[1:]],interval))
                    for col in all_collection)
    beam = sim.species[0]
    live = float(beam.q*beam.w.sum())
    injected = float(sim.emitters[0].emitted_charge)
    imbalance = abs(injected-live-collected)/abs(injected)
    assert imbalance<1e-7, imbalance
    if args.duration_ps >= 45:
        assert np.min(collection) < 0
    result = dict(solver="staircase control" if args.staircase_control else "off-grid cut cell",
                  mesh_um=[sim.grid.dz*1e6, sim.grid.dy*1e6], time_ps=sim.t*1e12,
                  injection_A_per_m=float(injection[-1]), injected_C_per_m=injected,
                  live_C_per_m=live, all_collection_C_per_m=collected,
                  charge_balance_relative=imbalance,
                  collected_charge_C_per_m=float(np.dot(collection[1:], np.diff(times))),
                  max_field_energy_J_per_m=float(energy.max()),
                  peak_collector_current_A_per_m=float(np.min(collection)))
    if not args.staircase_control:
        yee = sim.yee
        assert sampled>0 and max_continuity<1e-8
        result["cut_cells"] = len(yee.wall_trajectory.cut)
        result["cut_trajectories"] = sampled
        result["maximum_sampled_continuity_residual"] = max_continuity
        result["TE_field_energy_fraction"] = (yee.energy()-yee.tm_energy())/yee.energy()
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
