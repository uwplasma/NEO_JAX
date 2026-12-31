"""Gamma_c / Gamma_alpha kernels on analytic Boozer fields: omnigenous limit, bounds, forward-mode vs finite differences."""

import dataclasses
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from neo_jax.data_models import BoozerData
from neo_jax.fastion import FastIonBudget, _cuts, _event_rate, _first_event, _wells, fast_ion_proxies
from neo_jax.ripple import _cubic, _peval, _pder, _series, _stationary, size_budget

jax.config.update("jax_enable_x64", True)

NFP = 2
ES = np.linspace(0.3, 0.7, 5)
BUDGET = FastIonBudget(n_lines=8, n_transits=2, nodes_per_period=16, n_panel=16, n_level=24, n_well=24, n_dense=48)


def _data(amps, xm, xn):
    b = jnp.stack([jnp.ones(5)] + [a * jnp.ones(5) for a in amps], 1)
    z = jnp.zeros_like(b)
    return BoozerData(rmnc=z, zmns=z, lmns=z, bmnc=b, ixm=np.array([0, *xm]), ixn=np.array([0, *xn]), es=jnp.asarray(ES),
                      iota=0.4 + 0.1 * jnp.asarray(ES), curr_pol=jnp.ones(5), curr_tor=jnp.zeros(5), nfp=NFP)


def test_quasi_helical_single_harmonic_is_omnigenous():
    """B = 1 + eps cos(theta - N phi) depends on alpha only through a phase: dJ/dalpha = 0, so both vanish up to the finite window and quadrature (measured 6.4e-5 and 9.5e-4 against 1e-2 and 0.2 for a rippled field)."""
    gc, ga, ft = fast_ion_proxies(_data([0.15], [1], [NFP]), dataclasses.replace(BUDGET, nodes_per_period=24))
    assert float(gc[0]) < 1e-4 and float(ga[0]) < 1.5e-3 and 0.1 < float(ft[0]) < 0.6


def test_gamma_alpha_is_bounded_by_the_trapped_fraction():
    gc, ga, ft = fast_ion_proxies(_data([0.1, 0.03, 0.02], [1, 1, 2], [NFP, 0, NFP]), BUDGET)
    assert float(gc[0]) > 1e-3 and 0.0 <= float(ga[0]) <= float(ft[0]) + 1e-9


def test_forward_mode_matches_finite_differences():
    """``jvp`` against central differences: needs the roundoff-converged bounce roots of ``neo_jax.ripple`` (an unconverged root gave a derivative off by 100 %)."""
    def gamma_c(e):
        return fast_ion_proxies(_data([e, 0.03, 0.02], [1, 1, 2], [NFP, 0, NFP]), BUDGET)[0][0]

    e = 0.15
    jvp = float(jax.jvp(gamma_c, (e,), (1.0,))[1])
    fd = (float(gamma_c(e + 1e-3)) - float(gamma_c(e - 1e-3))) / 2e-3
    assert abs(jvp / fd - 1.0) < 0.03


def test_gamma_alpha_forward_mode_matches_finite_differences():
    """The ``jvp`` against a central difference at 3e-5 (agreement 2e-4).  At the 8-line test budget the value
    carries wiggles of 3e-5 (1e-4 relative), so steps of 1e-4 to 3e-4 give slopes 0.67 and 0.55 for 0.49."""
    def gamma_alpha(e):
        return fast_ion_proxies(_data([e, 0.03, 0.02], [1, 1, 2], [NFP, 0, NFP]), BUDGET)[1][0]

    e, h = 0.15, 3e-5
    jvp = float(jax.jvp(gamma_alpha, (e,), (1.0,))[1])
    fd = (float(gamma_alpha(e + h)) - float(gamma_alpha(e - h))) / (2 * h)
    assert abs(jvp / fd - 1.0) < 0.03


def test_well_slots_follow_the_field():
    """A ripple ``0.12 cos(4 nfp phi)`` deeper than the helical and toroidal terms puts a well in every ripple period at
    one pitch: ``4 nfp`` per transit (exact on ``B = 1 + 0.05 cos(4 nfp phi)``), above the default ``2 nfp n_transits + 4``.
    Outside ``jit`` the slots follow the field, also through ``grad`` (value and derivative equal those of a budget
    sized by hand; the derivative matches central differences at step 1e-5 to 0.1%), a smaller ``max_wells`` is
    refused, and under ``jit`` the default slots overflow to NaN."""
    nwell = 4 * NFP * BUDGET.n_transits
    with pytest.raises(ValueError, match=f"below the {nwell} wells"):
        size_budget(_data([0.05], [0], [4 * NFP]), dataclasses.replace(BUDGET, max_wells=nwell - 1))
    with pytest.raises(ValueError, match="max_wells"):
        size_budget(_data([0.06, 0.03, 0.12], [1, 1, 0], [NFP, 0, 4 * NFP]), dataclasses.replace(BUDGET, max_wells=12))

    def gamma_c(e, budget):
        return fast_ion_proxies(_data([0.06, 0.03, e], [1, 1, 0], [NFP, 0, 4 * NFP]), budget)[0][0]

    sized = jax.value_and_grad(gamma_c)(0.12, BUDGET)
    np.testing.assert_allclose(sized, jax.value_and_grad(gamma_c)(0.12, dataclasses.replace(BUDGET, max_wells=nwell + 8)), rtol=1e-12)
    assert np.all(np.isfinite(sized)) and np.isnan(jax.jit(gamma_c, static_argnums=1)(0.12, BUDGET))


def test_critical_slots_follow_the_field():
    """``B = 1 + 0.05 cos(4 nfp phi)`` has an extremum on every second node of a line and none inside a cell: 79 on the
    5 transits, against 70 default slots."""
    assert size_budget(_data([0.05], [0], [4 * NFP]), BUDGET).max_critical == 80


def _li383():
    with np.load(Path(__file__).parent / "fixtures" / "li383_low_res_boozer.npz") as f:
        z = jnp.zeros_like(f["bmnc"])
        return BoozerData(rmnc=z, zmns=z, lmns=z, nfp=3, ixm=f["ixm"], ixn=f["ixn"],
                          **{k: jnp.asarray(f[k]) for k in ("bmnc", "es", "iota", "curr_pol", "curr_tor")})


@pytest.mark.parametrize("through_vmex", [False, True])
def test_li383_fits_the_default_slots_under_jit(through_vmex):
    """VMEX's ``li383_low_res`` at s = 0.6 has 87 extrema on a line of 5 transits, 44 of them maxima.  The default slots
    hold them under ``jit`` (also through the jitted rows of VMEX): value and gradient equal those of the sized budget
    and nothing warns."""
    booz = _li383()
    sized = dataclasses.replace(BUDGET, max_critical=88)
    run = lambda b, budget: fast_ion_proxies(dataclasses.replace(booz, bmnc=b), budget)
    traced = run
    if through_vmex:
        adapter = pytest.importorskip("vmex.core.fastion")
        traced = lambda b, budget: adapter._proxies(dataclasses.replace(booz, bmnc=b), budget, 0.6)
    first = lambda f, budget: jax.value_and_grad(lambda b: jnp.ravel(f(b, budget)[0])[0])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="fast_ion_proxies")
        value, grad = jax.jit(first(traced, BUDGET))(booz.bmnc)
        jax.effects_barrier()
    want, want_grad = jax.jit(first(run, sized))(booz.bmnc)
    np.testing.assert_allclose(value, want, rtol=1e-12)
    np.testing.assert_allclose(grad, want_grad, atol=1e-10 * np.abs(want_grad).max())


@pytest.mark.parametrize("slots, effect", [(64, "gradients are unreliable"), (32, "44 of them maxima. The result is unreliable")])
def test_too_few_critical_slots_warn_and_stay_finite(slots, effect):
    """The 87 extrema of ``li383_low_res`` against 64 slots (the maxima fit) and 32 (they do not): finite value and
    gradient, and a warning that names the effect, the slots needed and the argument."""
    booz = _li383()
    budget = dataclasses.replace(BUDGET, max_critical=slots)
    with pytest.warns(RuntimeWarning, match=rf"87 extrema.*max_critical = {slots}, .*{effect}.*max_critical=87"):
        value, grad = jax.jit(jax.value_and_grad(lambda b: fast_ion_proxies(dataclasses.replace(booz, bmnc=b), budget)[0][0]))(booz.bmnc)
        jax.effects_barrier()
    assert np.isfinite(value) and np.all(np.isfinite(grad))


def test_repeated_events_do_not_change_the_loss_probability():
    """An outward bin before an inward one, each with 0.1 events on 16 lines of 4 transits: ``(1 - exp(-0.5))^2``.  The
    same events seen on ``r`` times more lines or transits give the same probability and derivative."""
    def loss(m, lines, transits):
        bud = FastIonBudget(n_lines=lines, n_transits=transits)
        out = jnp.array([[1.0], [0.0]]) * m * lines * transits / 64
        up, _, anyin = _first_event(out, out[::-1], _event_rate(bud))
        return up[0, 0] * anyin[0]

    q = np.exp(-0.5)
    for grid in [(16, 4), (32, 4), (16, 8), (48, 12), (8, 2)]:
        np.testing.assert_allclose(jax.value_and_grad(loss)(0.1, *grid), [(1 - q) ** 2, 10 * q * (1 - q)], rtol=1e-12)


@pytest.mark.parametrize("slots", [None, 1000])
def test_critical_slots_stop_at_the_candidates_of_a_coarse_line(slots):
    """A line of 20 cells has 60 candidate extrema, fewer than the default 64 slots: the default and an oversized
    ``max_critical`` equal 60 slots, with and without ``jit``."""
    booz = dataclasses.replace(_data([0.15, 0.03], [1, 0], [0, 1]), nfp=1)
    budget = FastIonBudget(n_lines=4, n_transits=1, n_extension=1, nodes_per_period=10, n_level=8)
    run = lambda b, slots: jnp.stack(fast_ion_proxies(dataclasses.replace(booz, bmnc=b), dataclasses.replace(budget, max_critical=slots)))
    want = run(booz.bmnc, 60)
    assert np.all(np.isfinite(want)) and want[0, 0] > 0
    for f in (run, jax.jit(run, static_argnums=1)):
        np.testing.assert_allclose(f(booz.bmnc, slots), want, rtol=1e-12)


def test_pitch_batches_reproduce_a_single_batch():
    """Values and reverse-mode derivatives do not depend on how the pitch values are batched."""
    def total(e, batch):
        budget = dataclasses.replace(BUDGET, pitch_batch=batch)
        out = jnp.stack(fast_ion_proxies(_data([e, 0.03, 0.02], [1, 1, 2], [NFP, 0, NFP]), budget)[:2])[:, 0]
        return out.sum(), out

    run = jax.jit(jax.value_and_grad(total, has_aux=True), static_argnums=1)
    (_, one), d_one = run(0.15, 10**6)
    (_, chunked), d_chunked = run(0.15, 100)
    np.testing.assert_allclose(chunked, one, rtol=1e-12)
    np.testing.assert_allclose(d_chunked, d_one, rtol=1e-10)


def test_gamma_alpha_is_smooth_in_the_field():
    """Nine amplitudes across 0.14-0.16: the second differences stay below 5 % of the change over the scan."""
    v = np.array([float(fast_ion_proxies(_data([e, 0.03, 0.02], [1, 1, 2], [NFP, 0, NFP]), BUDGET)[1][0])
                  for e in np.linspace(0.14, 0.16, 9)])
    assert np.abs(v[2:] - 2 * v[1:-1] + v[:-2]).max() < 0.05 * abs(v[-1] - v[0])


def _line(amp, damp, xm, xn, alpha, iota, n, turns):
    """Arguments ``(cs, pcs, edges)`` of ``_wells`` for one field line of ``n`` Hermite cells, and the cell length."""
    h = 2 * np.pi * turns / n
    phi = jnp.arange(n + 1) * h
    Bn, Bt, Bp, Btt, Btp, _ = _series(amp, xm, xn, alpha + iota * phi, phi, order=2)
    Sn, St, Sp = _series(damp, xm, xn, alpha + iota * phi, phi)
    cB, cT, cS = _cubic(Bn, Bp + iota * Bt, h), _cubic(Bt, Btp + iota * Btt, h), _cubic(Sn, Sp + iota * St, h)
    ta, tb = _stationary(cB)
    brk = jnp.stack([jnp.zeros(n), ta, tb, jnp.ones(n)], -1)
    iv = jnp.repeat(jnp.arange(n), 3)
    t0 = brk[:, :3].ravel()
    return ((cB, cT, cS), (iv, t0, brk[:, 1:].ravel(), _peval(cB[iv], t0)), _cuts(cB, ta, tb, h, n)), h


def test_long_well_with_many_humps_matches_adaptive_quadrature():
    """One well with 15 interior extrema, at a pitch 1e-5 above its highest hump, against scipy ``quad`` between the
    extrema.  Then both derivatives in the height of the humps, which move the bounce points, the cuts and the peaks."""
    from scipy.integrate import quad
    from scipy.interpolate import CubicHermiteSpline
    from scipy.optimize import brentq

    iota, alpha, n, dG, shear = 0.4, 0.7, 192, 0.1, 0.1
    xm, xn = np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0, 8.0])
    amp = lambda e: jnp.array([1.0, 0.15, 0.02, 0.04 + e], dtype=complex)
    damp = jnp.array([0.0, 0.05, 0.1, 0.02], dtype=complex)

    def line(e):
        return _line(amp(e), damp, xm, xn, alpha, iota, n, 3)

    ((cB, cT, cS), *_), h = line(0.0)
    phi = np.arange(n + 1) * h
    spline = lambda c: CubicHermiteSpline(phi, np.append(c[:, 0], _peval(c[-1], 1.0)), np.append(c[:, 1], _pder(c[-1], 1.0)) / h)
    B, T, S = map(spline, (cB, cT, cS))
    ext = B.derivative().roots(extrapolate=False)
    i, j = (int(np.argmax(np.where((ext > lo) & (ext < lo + 3), B(ext), 0.0))) for lo in (5.0, 11.0))      # the barriers
    b = B(ext[i + 1:j]).max() + 1e-5
    p1, p2 = brentq(lambda p: B(p) - b, ext[i], ext[i + 1], xtol=1e-14), brentq(lambda p: B(p) - b, ext[j - 1], ext[j], xtol=1e-14)
    ends = np.array([p1, *ext[i + 1:j], p2])
    assert len(ends) == 17

    def integral(f):
        def piece(lo, hi):
            c, d = 0.5 * (lo + hi), 0.5 * (hi - lo)
            return quad(lambda u: f(c + d * np.sin(u)) * d * np.cos(u), -np.pi / 2, np.pi / 2, epsabs=1e-12, epsrel=1e-11, limit=200)[0]
        return sum(map(piece, ends[:-1], ends[1:]))

    root = lambda p: np.sqrt(np.maximum(1 - B(p) / b, 1e-300))
    drift = lambda p: (1 - 0.5 * B(p) / b) / root(p) / B(p) ** 2
    exact = [integral(lambda p: 2 / root(p) / B(p)), -integral(lambda p: drift(p) * T(p)),
             integral(lambda p: dG * root(p) / B(p) - drift(p) * (S(p) + shear * (p - 0.5 * (p1 + p2)) * T(p)))]

    @jax.jit
    def kernel(e):
        out, _ = _wells(*line(e)[0], h, b, iota, dG, shear, n, 1.0, 8, 64, 1.0, 1.0)
        return jnp.stack(out[1:4])[:, jnp.argmin(jnp.abs(out[4] - 0.5 * (p1 + p2)))]

    np.testing.assert_allclose(kernel(0.0), exact, rtol=1e-6)
    fd = (kernel(1e-8) - kernel(-1e-8)) / 2e-8
    np.testing.assert_allclose(jax.jacfwd(kernel)(0.0), fd, rtol=1e-4)
    np.testing.assert_allclose(jax.jacrev(kernel)(0.0), jax.jacfwd(kernel)(0.0), rtol=1e-9)


def test_drift_integrals_are_the_derivatives_of_the_action():
    """``N = dJ/dalpha / G^`` and ``D = dJ/ds / G^`` of one well against finite differences of
    ``J = G^ int sqrt(1 - B/b) dphi / B`` (scipy bounce points and quadrature, independent of the kernel).

    ``B = 1 + e1(s) cos(theta - 2 phi) + e2 cos theta``, ``iota = 0.4 + 0.1 s``, ``G^ = 1 + 0.3 s``; the
    derivative in ``s`` follows the field line through the fixed midpoint of the well.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    nfp, nturn, text, nper, s0 = 2, 2, 1, 24, 0.5
    n, nstart, L = nfp * (nturn + text) * nper, nfp * nturn * nper, 2 * np.pi * nturn
    xm, xn = np.array([0.0, 1.0, 1.0]), np.array([0.0, 2.0, 0.0])
    e1 = lambda s: 0.10 + 0.2 * (s - 0.5)
    e2 = 0.04
    iota = lambda s: 0.4 + 0.1 * s
    Gh = lambda s: 1.0 + 0.3 * s
    B = lambda s, th, ph: 1 + e1(s) * np.cos(th - 2 * ph) + e2 * np.cos(th)
    amp = jnp.asarray([1.0, e1(s0), e2], dtype=complex)
    damp = jnp.asarray([0.0, 0.2, 0.0], dtype=complex)
    alpha, b = 0.7, 1.05
    line, h = _line(amp, damp, xm, xn, alpha, iota(s0), n, nturn + text)
    (win, vt, Nn, Dn, mid), _ = _wells(*line, h, b, iota(s0), 0.3 / Gh(s0), 0.1, nstart, 0.25 * L, 8, 64, 1.0, 1.0)
    k = int(np.argmax(np.asarray(win) * (np.asarray(vt) > 0)))
    assert float(win[k]) > 0.9
    centre = float(mid[k])

    def action(a, s):
        f = lambda p: B(s, a + iota(s) * p, p) - b
        lo = centre
        while f(lo) < 0:
            lo -= 0.01
        hi = centre
        while f(hi) < 0:
            hi += 0.01
        p1, p2 = brentq(f, lo, lo + 0.01), brentq(f, hi - 0.01, hi)
        c, d = 0.5 * (p1 + p2), 0.5 * (p2 - p1)

        def g(u):
            p = c + d * np.sin(u)
            return np.sqrt(max(1 - B(s, a + iota(s) * p, p) / b, 0.0)) / B(s, a + iota(s) * p, p) * d * np.cos(u)

        return Gh(s) * quad(g, -np.pi / 2, np.pi / 2, epsabs=1e-13, epsrel=1e-13)[0]

    d = 1e-5
    dJa = (action(alpha + d, s0) - action(alpha - d, s0)) / (2 * d)
    theta_c = alpha + iota(s0) * centre
    along = lambda s: action(theta_c - iota(s) * centre, s)
    dJs = (along(s0 + d) - along(s0 - d)) / (2 * d)
    np.testing.assert_allclose(float(Nn[k]) * Gh(s0), dJa, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(float(Dn[k]) * Gh(s0), dJs, rtol=1e-3, atol=1e-8)
