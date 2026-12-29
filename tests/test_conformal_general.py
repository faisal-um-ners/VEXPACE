"""General conformal walls: exact invariances and conservation laws for every material, boundary and geometry."""
import numpy as np
import pytest

pytest.importorskip("shapely", "2.1")

from picstudio.constants import c, e, eps0, me                  # noqa: E402
from picstudio.core.simulation import Simulation                # noqa: E402
from picstudio.model import model as M                          # noqa: E402

L = 4e-3


def model(geometry="2D-ZY", sides=None, n=40, objects=(), loaded=True, **sim):
    m = M.new_model(geometry, "electromagnetic")
    m["simulation"].update(dict(em_conductors="pec only", wall_treatment="conformal", initial_field="poisson"), **sim)
    m["parallel"].update(mode="serial")
    rz = geometry == "2D-RZ"
    m["domain"].update(z_min="0", z_max=str(L), nz=str(n), y_min="0", y_max=str(L / 2 if rz else L),
                       ny=str(n // 2 if rz else n))
    for k, b in m["boundaries"].items():
        field, particles = (sides or {}).get(k, ("conductor", "absorb"))
        b.update(field=field, particles=particles)
    m["species"] = [{"name": "electrons", "preset": "electron"}]
    m["objects"] = [dict(dict(name=f"o{i}", record_current=True), **o) for i, o in enumerate(objects)]
    if loaded:
        m["loaders"] = [dict(name="cloud", species="electrons", z0="0", z1=str(L), y0="0", y1=str(L),
                             density="1e15", ppc="4", temperature="8000")]
    return m


def run(m, steps=40):
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    for _ in range(steps):
        sim.step()
    return sim


def circle(material="conductor", zc=2.013e-3, yc=1.987e-3, r=0.83e-3, **kw):
    return dict(shape="circle", material=material, zc=str(zc), yc=str(yc), radius=str(r), **kw)


def gauss(sim):
    """Charge implied by div(eps E) minus the free charge, at the vacuum nodes."""
    s, y = sim.statics, sim.yee
    on = s.on_edges(y.edge0.astype(float), y.edge1.astype(float))
    q = eps0 * s.eps * s.face * s.on_edges(y.E0, y.E1) * on
    out = np.zeros(sim.grid.nnodes)
    np.add.at(out, s.a, q)
    np.add.at(out, s.b, -q)
    rho = sim.wall_charge.charge(sim.species)[:sim.grid.nnodes]
    inner = np.zeros(sim.grid.nnodes, dtype=bool)
    inner[s.free] = True
    return (out - rho)[inner], rho


CASES = {
    "metal": dict(objects=[circle()]),
    "copper": dict(objects=[circle("surface_impedance", surface_sigma="1e6")]),
    "dielectric": dict(objects=[circle("dielectric", eps_r="5")]),
    "absorber": dict(objects=[circle("absorber")]),
    "macroscopic": dict(objects=[circle("macroscopic", eps_r="3", mu_r="2", macro_sigma="0")]),
    "annulus with a slot": dict(objects=[
        dict(shape="annulus", material="conductor", zc="2.013e-3", yc="1.987e-3", radius="1.53e-3", radius_inner="1.1e-3"),
        dict(shape="rectangle", material="vacuum", z0="1.8e-3", z1="2.23e-3", y0="0", y1="1.5e-3")]),
    "ellipse on a dielectric": dict(objects=[
        dict(shape="polygon", material="dielectric", eps_r="4", points=f"0,0; {L},0; {L},0.93e-3; 0,1.71e-3"),
        dict(shape="ellipse", material="conductor", zc="2.013e-3", yc="1.6e-3", a="0.9e-3", b="0.5e-3")]),
    "expression": dict(objects=[dict(shape="expression", material="conductor",
                                     expression="(z-2.013e-3)**2+(y-1.987e-3)**2 < (0.83e-3)**2")]),
    "RZ sphere": dict(geometry="2D-RZ", objects=[circle(yc=0)]),
    "RZ dielectric sphere": dict(geometry="2D-RZ", objects=[circle("dielectric", yc=0, eps_r="3")]),
    "periodic": dict(sides={k: ("periodic", "periodic") for k in ("z_min", "z_max")}, objects=[circle(zc=0.31e-3), circle(zc=4.31e-3)]),
    "symmetry plane": dict(sides={"y_min": ("neumann", "reflect"), "z_max": ("neumann", "reflect")},
                           objects=[circle(yc=0.0), circle(zc=L, yc=L)]),
}


@pytest.mark.parametrize("name", CASES)
def test_gauss_law_holds_to_round_off(name):
    """Fields, deposit and initial field use the same cut cells: charge leaves only through surfaces."""
    kw = dict(CASES[name])
    m = model(**kw)
    sim = run(m, 0)
    r0, rho = gauss(sim)
    scale = np.abs(rho).max()
    assert np.abs(r0).max() < 1e-9 * scale
    start = sim.species[0].w.sum()
    objects = sides = 0.0
    for _ in range(40):
        sim.step()
    objects, sides = sim.coll_obj.sum(), sim.coll_side.sum()
    r1, _ = gauss(sim)
    assert sim.species[0].w.sum() * -e + objects + sides == pytest.approx(-e * start, rel=1e-10)
    assert np.isfinite(sim.yee.energy())
    solid = any(o["material"] in ("dielectric", "absorber") for o in kw["objects"])
    if not solid:
        assert np.abs(r1).max() < 1e-9 * scale
    else:
        # the charge that hit a dielectric or absorber stays there
        kept = sim.coll_obj[0]
        assert kept != 0
        assert r1.sum() == pytest.approx(kept, rel=0.35 if "ellipse" in name else 1e-9)
        assert np.abs(r1).max() > 1e-3 * scale


def beamlets(sim, z, y, uz, uy):
    sp = sim.species[0]
    n = len(z)
    sp.add(np.asarray(z), np.asarray(y), np.asarray(uz), np.asarray(uy), np.full(n, 0.1 * c), np.full(n, 1e7))


def cloud(seed, n, box):
    rng = np.random.default_rng(seed)
    return (rng.uniform(box[0], box[1], n), rng.uniform(box[2], box[3], n),
            rng.normal(0, 0.3 * c, n), rng.normal(0, 0.3 * c, n))


@pytest.mark.parametrize("material", ["conductor", "surface_impedance", "dielectric", "macroscopic", "lossy"])
def test_periodic_result_does_not_depend_on_where_the_seam_is(material):
    """The same array of cylinders with the seam between them, or through them (moved by 20 cells)."""
    per = {k: ("periodic", "periodic") for k in ("z_min", "z_max")}
    kw = dict(surface_sigma="1e6", eps_r="4", mu_r="2", macro_sigma="0.1", loss_spec="conductivity", sigma="0.1")
    a = run(model(sides=per, objects=[circle(material, **kw)], loaded=False), 0)
    b = run(model(sides=per, objects=[circle(material, zc=0.013e-3, **kw), circle(material, zc=4.013e-3, **kw)],
                  loaded=False), 0)
    z, y, uz, uy = cloud(3, 400, (0, L, 0.02e-3, L - 0.02e-3))
    ok = a.yee.wall_trajectory.contains(z, y)
    z, y, uz, uy = z[ok], y[ok], uz[ok], uy[ok]
    beamlets(a, z, y, uz, uy)
    beamlets(b, (z - L / 2) % L, y, uz, uy)
    for _ in range(60):
        a.step()
        b.step()
    assert a.species[0].n == b.species[0].n < len(z)
    scale = np.abs(a.yee.E0).max()
    assert scale > 0
    np.testing.assert_allclose(np.roll(a.yee.E0, 20, axis=0), b.yee.E0, atol=1e-7 * scale)
    np.testing.assert_allclose(np.roll(a.yee.E1[:-1], 20, axis=0), b.yee.E1[:-1], atol=1e-7 * scale)
    np.testing.assert_allclose(np.sort(a.species[0].y), np.sort(b.species[0].y), atol=1e-9 * L)


@pytest.mark.parametrize("material", ["conductor", "surface_impedance", "dielectric", "macroscopic"])
def test_symmetry_plane_equals_the_mirrored_full_model(material):
    kw = dict(surface_sigma="1e6", eps_r="4", mu_r="2")
    full = run(model(objects=[circle(material, yc=L / 2, **kw)], loaded=False), 0)
    half = model(sides={"y_min": ("neumann", "reflect")}, objects=[circle(material, yc=L / 2, **kw)], loaded=False)
    half["domain"].update(y_min=str(L / 2), ny="20")
    half = run(half, 0)
    # the charges stay off the cylinder (its cut cells are not triangulated as mirror images) and off
    # the plane (a crossing is one track in the full model and two in the half); their waves scatter
    z, y, uz, uy = cloud(5, 300, (0.02e-3, 0.5e-3, L / 2 + 0.02e-3, L - 0.02e-3))
    uz, uy = -np.abs(uz), np.abs(uy)
    beamlets(half, z, y, uz, uy)
    beamlets(full, np.r_[z, z], np.r_[y, L - y], np.r_[uz, uz], np.r_[uy, -uy])
    half.dt = full.dt = min(half.dt, full.dt)
    for _ in range(50):
        half.step()
        full.step()
    assert 2 * half.species[0].n == full.species[0].n
    scale = np.abs(full.yee.E0).max()
    np.testing.assert_allclose(full.yee.E0[:, 20:], half.yee.E0, atol=1e-7 * scale)
    np.testing.assert_allclose(full.yee.B2[:, 20:], half.yee.B2, atol=1e-7 * scale / c)


def test_compiled_particle_code_matches_the_reference_formulas():
    m = model(objects=[circle("surface_impedance", surface_sigma="1e6"), circle(zc=0.7e-3, yc=0.6e-3, r=0.3e-3)])
    fast, slow = run(m, 0), run(m, 0)
    slow.yee.deposit_cut = type(slow.yee).deposit_cut.__get__(slow.yee)     # the recorded Python path
    for _ in range(15):
        fast.step()
        slow.step()
    y = slow.yee
    near = np.flatnonzero(~y.interior(slow.species[0].z, slow.species[0].y))[:200]
    z, r = slow.species[0].z[near], slow.species[0].y[near]
    exact = np.array([y.gather_e(a, b) for a, b in zip(z, r)]).T
    np.testing.assert_allclose(y.gather_near(z, r), exact, atol=1e-9 * np.abs(exact).max())
    np.testing.assert_allclose(fast.yee.E0, slow.yee.E0, atol=1e-10 * np.abs(slow.yee.E0).max())
    assert fast.species[0].n == slow.species[0].n


@pytest.mark.parametrize("geometry", ["2D-ZY", "2D-RZ"])
def test_secondaries_leave_the_true_wall(geometry):
    """Constant yield 1/2, elastic and specular: half the beam comes back mirrored at the wall normal."""
    m = model(geometry, objects=[circle(yc=0 if geometry == "2D-RZ" else L / 2, zc=L / 2, r=1e-3, see_enabled=True, see_electron="constant",
                                        see_const_true="0", see_const_elastic="0.5", see_elastic_type="specular",
                                        see_const_E_max="1e9")], loaded=False)
    sim = run(m, 0)
    n = 400
    y0 = np.linspace(0.3e-3, 0.7e-3, n) + (0 if geometry == "2D-RZ" else L / 2)
    sp = sim.species[0]
    sp.add(np.full(n, 0.6e-3), y0, np.full(n, 0.3 * c), np.zeros(n), np.zeros(n), np.full(n, 1e-3))
    for _ in range(300):
        sim.step()
        if (sp.u0 < 0.05 * c).all():
            break
    assert sp.n == pytest.approx(n / 2, abs=3.5 * np.sqrt(n) / 2)
    assert sim.coll_obj[0] == pytest.approx(-(n - sp.n) * 1e-3 * e, rel=1e-9)
    speed = np.sqrt(sp.u0 ** 2 + sp.u1 ** 2 + sp.u2 ** 2)
    np.testing.assert_allclose(speed, 0.3 * c, rtol=1e-6)
    # an incoming ray at height h hits a circle of radius a at sin(t) = h / a and leaves at pi - 2 t
    if geometry == "2D-ZY":
        t = np.arcsin(np.linspace(0.3, 0.7, n))
        allowed = -np.cos(2 * t) * 0.3 * c
        assert all(np.min(np.abs(allowed - u)) < 4e-3 * c for u in sp.u0)


def test_object_emission_covers_the_true_surface():
    """A prescribed current density from a circle emits J x 2 pi r (the painted staircase gives 4/pi more)."""
    m = model(objects=[circle(r=0.83e-3)], loaded=False)
    m["emitters"] = [dict(name="gun", species="electrons", model="beam", surface="object", object="o0",
                          current_density="-1000", energy="1e4")]
    sim = run(m, 1)
    assert sim.emit_acc[0] / sim.dt == pytest.approx(-1000 * 2 * np.pi * 0.83e-3, rel=2e-4)
    assert sim.species[0].n > 0 and sim.coll_obj[0] == 0


def test_field_emission_uses_the_true_surface_field():
    """Fowler-Nordheim current of a biased round wire in a round tube: E = V / (a ln(b/a)) all around."""
    from picstudio.sources.emitters import fowler_nordheim_J
    V, a, b = 2e4, 0.5e-3, 1.7e-3
    m = model(em_conductors="rf-compatible dc bias", loaded=False, objects=[
        dict(shape="rectangle", material="conductor", z0="-1", z1="1", y0="-1", y1="1", voltage=str(V)),
        circle("vacuum", 2e-3, 2e-3, b), circle("conductor", 2e-3, 2e-3, a, voltage="0")], n=80)
    m["emitters"] = [dict(name="fn", species="electrons", model="fowler_nordheim", surface="object", object="o2",
                          work_function="4.5", beta="100", particles_per_cell="1")]
    sim = run(m, 0)
    em = sim.emitters[0]
    E = V / (a * np.log(b / a))
    En = em.wall_surface_field()
    assert np.average(En, weights=em.area) == pytest.approx(-E, rel=0.01)
    assert np.abs(En / -E - 1).max() < 0.05
    sim.step()
    assert -sim.emit_acc[0] / sim.dt == pytest.approx(fowler_nordheim_J(E, 4.5, 100.0) * 2 * np.pi * a, rel=0.1)   # J ~ E^20 here


def test_wave_source_works_with_conformal_walls():
    """A TEM port between plates: the wave has the requested field with and without conformal walls."""
    out = {}
    for treatment in ("conformal", "staircase"):
        m = model(sides={"z_min": ("absorbing", "absorb"), "z_max": ("absorbing", "absorb")}, loaded=False,
                  wall_treatment=treatment, n=80,
                  objects=[dict(shape="rectangle", material="conductor", z0="0", z1=str(L), y0="0", y1="1e-3"),
                           dict(shape="rectangle", material="conductor", z0="0", z1=str(L), y0="3e-3", y1=str(L))])
        m["sources"] = [dict(name="port", type="tem_port", z_position="1e-3", voltage="100*sin(2*pi*150e9*t)",
                             inner="1e-3", outer="3e-3")]
        sim = run(m, 0)
        seen = []
        while sim.t < 2e-11:
            sim.step()
            seen.append(sim.yee.E1[40, 40])
        out[treatment] = np.abs(seen).max()
    assert out["staircase"] == pytest.approx(100 / 2e-3, rel=0.03)
    assert out["conformal"] == pytest.approx(out["staircase"], rel=2e-3)


def test_time_dependent_voltage_is_held():
    m = model(em_conductors="held at their potentials", loaded=False,
              objects=[dict(shape="rectangle", material="conductor", z0="-1", z1="1", y0="-1", y1="1"),
                       circle("vacuum", 2e-3, 2e-3, 1.7e-3), circle("conductor", 2e-3, 2e-3, 0.5e-3, voltage="1e3*t/1e-11")])
    sim = run(m, 20)
    s = sim.statics
    drop = -np.sum((sim.yee.static0 * sim.grid.dz)[:20, 20])
    assert abs(drop) == pytest.approx(1e3 * sim.t / 1e-11, rel=0.25)
    assert s.flux_from(s.objects[2], sim.yee.static0, sim.yee.static1) == pytest.approx(
        2 * np.pi * eps0 / np.log(3.4) * 1e3 * sim.t / 1e-11, rel=0.01)


def test_potential_of_constant_voltages_is_written():
    """phi was lost during set-up: concentric cylinders, phi = V ln(r / a) / ln(b / a)."""
    a, b, V = 1e-3, 2.5e-3, 100.0
    m = M.new_model("2D-ZY", "electromagnetic")
    m["simulation"].update(em_conductors="held at their potentials", initial_field="none", wall_treatment="conformal")
    m["parallel"].update(mode="serial")
    m["domain"].update(z_min="-2.77e-3", z_max="2.77e-3", nz="48", y_min="-2.77e-3", y_max="2.77e-3", ny="48")
    m["objects"] = [dict(name="anode", shape="rectangle", material="conductor", z0="-3e-3", z1="3e-3",
                         y0="-3e-3", y1="3e-3", voltage=str(V)),
                    dict(name="gap", shape="circle", material="vacuum", zc="0", yc="0", radius=str(b)),
                    dict(name="cathode", shape="circle", material="conductor", zc="0", yc="0", radius=str(a),
                         voltage="0")]
    for side in m["boundaries"].values():
        side.update(field="conductor", particles="absorb", voltage=str(V))
    m["species"] = [{"name": "electrons", "preset": "electron"}]
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    for _ in range(3):
        sim.step()
    phi = sim.field_snapshot()["phi"]
    assert np.shape(phi) == sim.grid.shape
    Z, Y = np.meshgrid(sim.grid.z, sim.grid.y, indexing="ij")
    r = np.hypot(Z, Y)
    gap = (r > a) & (r < b)
    np.testing.assert_allclose(phi[gap], V * np.log(r[gap] / a) / np.log(b / a), atol=0.01 * V)


@pytest.mark.parametrize("name", ["metal", "copper", "annulus with a slot", "RZ sphere", "periodic", "symmetry plane"])
def test_merged_cells_obey_faraday(name):
    """The edge inside a merged cell gets the field that keeps B equal on both sides; no node gains charge."""
    sim = run(model(**CASES[name]), 0)
    y = sim.yee
    G, back, _, group, wall = y.join
    assert G.shape[0] > 0
    rng = np.random.default_rng(1)
    y.E0 += 1e3 * rng.normal(size=y.E0.shape) * y.edge0
    y.E1 += 1e3 * rng.normal(size=y.E1.shape) * y.edge1
    if y.seam0:
        y.E0[:, -1] = y.E0[:, 0]
    if y.seam1:
        y.E1[-1, :] = y.E1[0, :]
    edges = lambda: np.r_[y.E0[y.b_edge0], y.E1[y.b_edge1], y._box_field()]     # noqa: E731
    before, e = gauss(sim)[0], edges()
    energy = y.tm_energy()
    y._equalize()
    if y.seam0:
        y.E0[:, -1] = y.E0[:, 0]
    if y.seam1:
        y.E1[-1, :] = y.E1[0, :]
    assert np.abs(G @ edges() + wall * y.wall_e[group]).max() < 1e-9 * np.abs(G @ e).max()
    assert np.abs(gauss(sim)[0] - before).max() < 1e-9 * np.abs(before).max()
    if not y.wall_cells.size:
        assert y.tm_energy() <= energy


@pytest.mark.parametrize("geometry", ["2D-ZY", "2D-RZ"])
def test_round_cathode_emits_evenly(geometry):
    """Space-charge-limited emission from a round cathode: no electron falls back, no empty sector."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
    from bench_conformal import DIODE, diode_model, scl_current, simulation
    m = diode_model(geometry, 48)
    m["emitters"][0]["near_cathode_correction"] = True
    m["objects"][2]["record_current"] = True
    sim = simulation(m)
    emitter, late, anode, cathode = sim.emitters[0], sim.n_steps // 2, 0.0, 0.0
    for n in range(sim.n_steps):
        if n == late:
            start = emitter.emitted_charge
        sim.coll_obj[:] = 0
        sim.step()
        if n >= late:
            anode, cathode = anode - sim.coll_obj[0], cathode - sim.coll_obj[1]
    emitted = start - emitter.emitted_charge
    a, b, V = DIODE.values()
    exact = scl_current(b / a, V, geometry == "2D-RZ") / (a if geometry == "2D-ZY" else 1.0)
    assert cathode < 0.01 * emitted
    assert anode / ((sim.n_steps - late) * sim.dt) == pytest.approx(exact, rel=0.03)
    sp = sim.species[0]
    z, y, w = sp.z[:sp.n], sp.y[:sp.n], sp.w[:sp.n]
    if geometry == "2D-ZY":
        share = np.histogram(np.arctan2(y, z), 24, (-np.pi, np.pi), weights=w)[0]
    else:
        share = np.histogram(z / np.hypot(z, y), 12, (-1, 1), weights=w)[0]       # equal solid angles
    assert share.min() > 0.75 * share.mean()


SINGLE_PASS = {"metal", "copper", "dielectric", "absorber", "annulus with a slot", "ellipse on a dielectric", "expression"}


@pytest.mark.parametrize("name", CASES)
def test_fast_step_equals_the_general_one(name):
    """One Yee pass with replaced wall cells, compiled particle tests and the joint push change nothing."""
    fast, slow = run(model(**CASES[name]), 0), run(model(**CASES[name]), 0)
    assert fast.yee.single_pass == (name in SINGLE_PASS)
    slow.yee.single_pass = False
    slow._push_conformal = lambda sp: slow._push_host_P(sp, slow.grid, *sp.arrays()[:5], None)
    slow.yee.interior = lambda z, y: super(type(slow.yee), slow.yee).interior(z, y)
    n = fast.species[0].n
    for _ in range(150):
        fast.step()
        slow.step()
    a, b = fast.species[0], slow.species[0]
    assert a.n == b.n < n
    for u, v in zip(a.arrays(), b.arrays()):
        np.testing.assert_allclose(u[:a.n], v[:a.n], atol=1e-10 * np.abs(v[:a.n]).max())
    for k in ("E0", "E1", "E2", "B0", "B1", "B2"):
        u, v = getattr(fast.yee, k), getattr(slow.yee, k)
        np.testing.assert_allclose(u, v, atol=1e-10 * np.abs(v).max(), err_msg=k)
    assert fast.yee.energy() == pytest.approx(slow.yee.energy(), rel=1e-11)
    np.testing.assert_allclose(fast.coll_obj, slow.coll_obj, rtol=1e-10)


def test_current_on_a_closed_edge_is_refused():
    sim = run(model(objects=[circle()]), 1)
    y = sim.yee
    i, j = np.argwhere(~y.edge0)[0]
    Fz = np.zeros((sim.grid.nz + 11, sim.grid.ny + 11))
    Fz[i + 5, j + 5] = 1.0
    with pytest.raises(ValueError, match="closed edge"):
        y.set_J(Fz, 0 * Fz, 0 * Fz, 5, sim.dt)
