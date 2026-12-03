from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from neo_jax import NeoConfig, api, build_surface_problem
from neo_jax.api import load_boozmn, run_booz_xform, run_neo
from neo_jax.io import booz_xform_to_boozerdata
from neo_jax.results import NeoResults

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _orbits_fast_paths():
    boozmn = FIXTURES / "orbits" / "boozmn_ORBITS_FAST.nc"
    return boozmn


def test_run_neo_boozmn_basic():
    boozmn = _orbits_fast_paths()
    # Surfaces specified by s in [0,1] should map to nearest jlist indices.
    config = NeoConfig(surfaces=[0.5, 0.75], theta_n=25, phi_n=25)
    results = run_neo(boozmn, config=config, use_jax=True)

    assert isinstance(results, NeoResults)
    assert len(results) == 2
    assert results.epsilon_effective.shape == (2,)
    assert results[0].epsilon_effective_by_class.ndim == 1
    # ORBITS_FAST jlist maps s≈0.5->64 and s≈0.75->96.
    assert results[0].flux_index == 64
    assert results[1].flux_index == 96


def test_run_neo_boozer_matches_boozmn():
    boozmn = _orbits_fast_paths()
    config = NeoConfig(surfaces=[64, 96], theta_n=25, phi_n=25)

    booz = load_boozmn(boozmn, surfaces=config.surfaces)
    res_boozmn = run_neo(boozmn, config=config, use_jax=True)
    res_boozer = run_neo(booz, config=config, use_jax=True)

    assert np.allclose(res_boozer.epsilon_effective, res_boozmn.epsilon_effective, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize("surfaces", [[2, 1], [0.75, 0.5], [2, 0.75]])
def test_run_booz_xform_dict(monkeypatch, use_jax, surfaces):
    boozmn = _orbits_fast_paths()
    config = NeoConfig(surfaces=surfaces, theta_n=25, phi_n=25)

    import netCDF4

    with netCDF4.Dataset(boozmn) as ds:
        booz = {
            "nfp_b": ds.variables["nfp_b"][:],
            "ns_b": ds.variables["ns_b"][:],
            "ixm_b": ds.variables["ixm_b"][:],
            "ixn_b": ds.variables["ixn_b"][:],
            "iota_b": ds.variables["iota_b"][:],
            "buco_b": ds.variables["buco_b"][:],
            "bvco_b": ds.variables["bvco_b"][:],
            "rmnc_b": ds.variables["rmnc_b"][:],
            "zmns_b": ds.variables["zmns_b"][:],
            "pmns_b": ds.variables["pmns_b"][:],
            "bmnc_b": ds.variables["bmnc_b"][:],
            "jlist": ds.variables["jlist"][:],
        }

    es = (booz["jlist"]-1.5)/(int(booz["ns_b"])-1)
    rows = [int(np.argmin(abs(es-s))) if isinstance(s, float) else s-1 for s in surfaces]
    radial = np.asarray(booz["jlist"])[rows]-1
    monkeypatch.setattr(api, "run_boozer", lambda data, **kwargs: data)
    data = run_booz_xform(booz, config=config, use_jax=use_jax)
    for field, raw in (("iota", "iota_b"), ("curr_tor", "buco_b"), ("curr_pol", "bvco_b")):
        np.testing.assert_array_equal(getattr(data, field), np.asarray(booz[raw])[radial])
    np.testing.assert_allclose(data.es, es[rows], rtol=1e-14)
    np.testing.assert_array_equal(data.bmnc, np.asarray(booz["bmnc_b"])[rows])


def test_booz_xform_to_boozerdata_jax():
    boozmn = _orbits_fast_paths()
    import jax
    import jax.numpy as jnp
    import netCDF4

    def _to_jnp(var):
        arr = var[:]
        if isinstance(arr, np.ma.MaskedArray):
            arr = arr.filled()
        return jnp.asarray(arr)

    with netCDF4.Dataset(boozmn) as ds:
        booz = {
            "nfp_b": _to_jnp(ds.variables["nfp_b"]),
            "ns_b": _to_jnp(ds.variables["ns_b"]),
            "jlist": _to_jnp(ds.variables["jlist"]),
            "ixm_b": _to_jnp(ds.variables["ixm_b"]),
            "ixn_b": _to_jnp(ds.variables["ixn_b"]),
            "iota_b": _to_jnp(ds.variables["iota_b"]),
            "buco_b": _to_jnp(ds.variables["buco_b"]),
            "bvco_b": _to_jnp(ds.variables["bvco_b"]),
            "rmnc_b": _to_jnp(ds.variables["rmnc_b"]),
            "zmns_b": _to_jnp(ds.variables["zmns_b"]),
            "pmns_b": _to_jnp(ds.variables["pmns_b"]),
            "bmnc_b": _to_jnp(ds.variables["bmnc_b"]),
        }

    data = booz_xform_to_boozerdata(booz, use_jax=True)
    assert isinstance(data.rmnc, jax.Array)


def test_results_alias_access():
    boozmn = _orbits_fast_paths()
    config = NeoConfig(surfaces=[64], theta_n=25, phi_n=25)
    results = run_neo(boozmn, config=config, use_jax=True)

    assert results[0]["epstot"] == results[0].epsilon_effective
    assert np.isclose(results["epstot"][0], results.epsilon_effective[0])
    assert np.isclose(results["s"][0], results.s[0])
    assert np.isclose(results["sqrt_s"][0], results.sqrt_s[0])
    assert np.isclose(results["r_eff"][0], results.r_eff[0])


def test_jax_surface_scan_normalizes_error_policy() -> None:
    boozmn = _orbits_fast_paths()
    config = NeoConfig(surfaces=[64], theta_n=25, phi_n=25, rational_surface_policy="ERROR")
    results = run_neo(boozmn, config=config, use_jax=True, jax_surface_scan=True)

    assert not isinstance(results, NeoResults)
    assert np.asarray(results.eps_eff).shape == (1,)


def test_jax_surface_kernel_reuses_compile_with_new_coefficients():
    from dataclasses import replace

    from neo_jax.driver import _solve_surfaces

    booz = load_boozmn(_orbits_fast_paths())
    config = NeoConfig(surfaces=[64], theta_n=17, phi_n=17, npart=8, multra=1,
                       nstep_per=8, nstep_min=4, nstep_max=8, max_m_mode=6, max_n_mode=12)
    first = run_neo(booz, config=config, jax_surface_scan=True)
    np.asarray(first.eps_eff)
    compiled = _solve_surfaces._cache_size()
    scaled = replace(booz, bmnc=booz.bmnc * 1.01)
    second = run_neo(scaled, config=config, jax_surface_scan=True)
    np.asarray(second.eps_eff)
    assert _solve_surfaces._cache_size() == compiled
    np.testing.assert_allclose(second.diagnostics['b_ref'],
                               first.diagnostics['b_ref'] * 1.01, rtol=1e-10)


@pytest.mark.parametrize("platform_api", [True, False])
def test_surface_schedules_preserve_outputs_and_derivatives(monkeypatch, platform_api):
    from dataclasses import replace

    from neo_jax.driver import _solve_surfaces
    from neo_jax.integrate import FlintParams

    if not platform_api:
        monkeypatch.delattr(jax.lax, "platform_dependent", raising=False)
    kernel = jax.jit(_solve_surfaces.__wrapped__, static_argnums=(2, 3, 4, 5, 6))
    data = load_boozmn(_orbits_fast_paths(), surfaces=[64, 96])
    params = FlintParams(npart=8, multra=1, nstep_per=8, nstep_min=20,
                         nstep_max=40, acc_req=0.02, no_bins=8, calc_nstep_max=0)
    indices = jnp.arange(2, dtype=jnp.int32)
    outputs, tangents = [], []
    for sequential in ((None, False, True) if platform_api else (None, True)):
        def solve(booz):
            return kernel(booz, indices, params, 17, 17, 2, sequential)
        result = solve(data)
        assert all(np.all(np.isfinite(np.asarray(value))) for value in result)
        outputs.append(result)
        def objective(scale):
            values = solve(replace(data, rmnc=data.rmnc * (1 + 0.01 * scale)))
            return jnp.stack((values[0].sum(), values[-1].sum()))
        _, tangent = jax.jvp(objective, (jnp.array(0.0),), (jnp.array(1.0),))
        finite_difference = (objective(1e-3) - objective(-1e-3)) / 2e-3
        assert np.all(np.isfinite(tangent)) and abs(float(tangent[-1])) > 0
        np.testing.assert_allclose(tangent, finite_difference, rtol=1e-5, atol=1e-12)
        tangents.append(tangent)
    for output, tangent in zip(outputs[1:], tangents[1:]):
        for value, expected in zip(output, outputs[0]):
            np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(tangent, tangents[0], rtol=1e-8, atol=1e-12)


def test_build_surface_problem_maps_s():
    boozmn = _orbits_fast_paths()
    booz = load_boozmn(boozmn)
    config = NeoConfig(surfaces=[0.5], theta_n=25, phi_n=25)
    problem = build_surface_problem(booz, config, surface=0.5)

    assert 0 <= problem.surface_index < len(booz.es)
    assert problem.Rmajor > 0.0


@pytest.mark.parametrize("kind", ["numpy", "jax", "object"])
@pytest.mark.parametrize("use_jax", [False, True])
def test_mapping_preparation_preserves_backend(monkeypatch, kind, use_jax):
    data = load_boozmn(_orbits_fast_paths(), surfaces=[64])
    names = dict(rmnc="rmnc_b", zmns="zmns_b", lmns="pmns_b", bmnc="bmnc_b",
                 ixm="ixm_b", ixn="ixn_b", iota="iota_b", curr_tor="buco_b", curr_pol="bvco_b")
    mapping = {target: np.asarray(getattr(data, source)) for source, target in names.items()}
    mapping.update(nfp_b=data.nfp, s_b=np.asarray(data.es))
    if kind == "jax":
        mapping = jax.tree_util.tree_map(jnp.asarray, mapping)
    elif kind == "object":
        mapping = SimpleNamespace(**mapping)
    captured = {}
    def capture(booz, **kwargs):
        captured.update(kwargs)
        return booz
    monkeypatch.setattr(api, "run_boozer", capture)
    result = api.run_booz_xform(mapping, use_jax=use_jax)
    expected = jax.Array if use_jax and kind != "numpy" else np.ndarray
    assert isinstance(result.bmnc, expected)
    np.testing.assert_array_equal(result.bmnc, data.bmnc)
    assert captured["use_jax"] == use_jax


def test_mixed_mapping_keeps_coefficient_derivatives(monkeypatch):
    data = load_boozmn(_orbits_fast_paths(), surfaces=[64])
    mapping = {name+"_b": np.asarray(getattr(data, name)) for name in ("rmnc", "zmns", "bmnc")}
    mapping.update(pmns_b=np.asarray(data.lmns), nfp_b=data.nfp, ixm_b=np.asarray(data.ixm),
                   ixn_b=np.asarray(data.ixn), iota_b=np.asarray(data.iota),
                   buco_b=np.asarray(data.curr_tor), bvco_b=np.asarray(data.curr_pol), s_b=np.asarray(data.es))
    monkeypatch.setattr(api, "run_boozer", lambda booz, **kwargs: jnp.sum(booz.bmnc**2))
    def objective(coefficients):
        return api.run_booz_xform(dict(mapping, bmnc_b=coefficients))
    coefficients = jnp.asarray(data.bmnc)
    np.testing.assert_allclose(jax.grad(objective)(coefficients), 2*coefficients, atol=1e-14)


@pytest.mark.parametrize("sequential", [None, True, False])
@pytest.mark.parametrize("source_kind", ["file", "data", "mapping"])
def test_surface_schedule_reaches_numerical_kernel(monkeypatch, sequential, source_kind):
    from neo_jax import driver

    data = load_boozmn(_orbits_fast_paths(), surfaces=[64])
    source = _orbits_fast_paths() if source_kind == "file" else data
    if source_kind == "mapping":
        names = dict(rmnc="rmnc_b", zmns="zmns_b", lmns="pmns_b", bmnc="bmnc_b",
                     ixm="ixm_b", ixn="ixn_b", iota="iota_b", curr_tor="buco_b", curr_pol="bvco_b")
        source = {target: np.asarray(getattr(data, name)) for name, target in names.items()}
        source.update(nfp_b=data.nfp, s_b=np.asarray(data.es))
    seen = []
    def capture(booz, indices, *args, sequential=None, reverse_mode=False):
        seen.append(sequential)
        return (jnp.ones(indices.shape),) * 9 + (booz.es[indices], booz.iota[indices],
                                               jnp.ones(indices.shape), jnp.ones(indices.shape))
    monkeypatch.setattr(driver, "_solve_surfaces", capture)
    config = NeoConfig(sequential=sequential, surfaces=[64] if source_kind == "file" else None)
    result = run_neo(source, config=config, jax_surface_scan=True)
    assert seen == [sequential] and NeoConfig().sequential is None
    assert NeoConfig([1], 32, 16).theta_n == 32  # Existing positional calls retain their meaning.
    np.testing.assert_array_equal(result.eps_eff, [1.0])


def test_asymmetric_ripple_identities():
    """Zero sine tables reproduce the symmetric path; the mirror image keeps the ripple."""
    from neo_jax.api import run_boozer
    from neo_jax.data_models import BoozerData

    m, n = np.array([0, 0, 1, 1, 1, 2]), np.array([0, 2, 0, 2, -2, 0])
    cosine = dict(rmnc=[10, .2, 1, .1, .05, .02], zmns=[0, .1, 1, .05, -.03, .01],
                  lmns=[0, .02, .03, .01, 0, 0], bmnc=[1, .03, -.1, .04, .02, .01])
    sine = dict(rmns=[0, .05, .03, .02, .01, .004], zmnc=[.04, .03, .02, .01, .02, 0],
                lmnc=[.01, .01, .02, 0, .01, 0], bmns=[0, .02, .03, .015, -.01, .005])
    config = NeoConfig(surfaces=[1], theta_n=32, phi_n=32)

    def ripple(scale=None):
        tables = {k: np.asarray(v, float)[None] for k, v in cosine.items()}
        if scale is not None:  # the mirror image flips every sine partner
            tables.update({k: scale*np.asarray(v, float)[None] for k, v in sine.items()})
        booz = BoozerData(ixm=m, ixn=n, nfp=2, es=np.array([.5]), iota=np.array([.4142135623]),
                          curr_pol=np.array([10.]), curr_tor=np.array([0.]), **tables)
        return float(run_boozer(booz, config=config)[0].epsilon_effective)

    assert ripple(0.) == ripple()
    plus, minus = ripple(1.), ripple(-1.)
    # Equal only up to the finite field-line length (relative 1e-3 to 5e-3 measured).
    np.testing.assert_allclose(minus, plus, rtol=1e-2)
    assert abs(plus - ripple()) > 0.1 * plus
