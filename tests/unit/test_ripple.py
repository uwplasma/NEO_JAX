"""Bounce-integral effective ripple: analytic anchors, cross-code references, gradients, convergence."""

import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from neo_jax import BoozerData, RippleBudget, booz_xform_to_boozerdata_jax, effective_ripple_3_2, ripple_convergence

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ripple"
NFP = 2


def _torus(modes, iota=0.41, current=0.0, r=0.2, R0=5.0, shift=None, nfp=NFP):
    """Large-aspect-ratio Boozer surface, |B| = 1 + sum a cos(m theta - n phi), circular section.

    ``shift = (c, d)`` rotates the Boozer angles, which produces the sine partners of every table.
    """
    xm = np.array([0, 1] + [m for m, _, _ in modes], float)
    xn = np.array([0, 0] + [n for _, n, _ in modes], float)
    b, rm, zs = np.zeros(xm.size), np.zeros(xm.size), np.zeros(xm.size)
    b[0], rm[0], rm[1], zs[1] = 1.0, R0, r, r
    b[2:] = [a for _, _, a in modes]
    zero = np.zeros((1, xm.size))
    kwargs = {}
    if shift is not None:
        delta = xm * shift[0] - xn * shift[1]
        c, s = np.cos(delta), np.sin(delta)
        kwargs = dict(bmns=(-b * s)[None], rmns=(-rm * s)[None], zmnc=(zs * s)[None])
        b, rm, zs = b * c, rm * c, zs * c
    return BoozerData(rmnc=rm[None], zmns=zs[None], lmns=zero, bmnc=b[None], ixm=xm, ixn=xn, es=np.array([0.5]),
                      iota=np.array([iota]), curr_pol=np.array([R0]), curr_tor=np.array([current]), nfp=nfp,
                      **({"lmnc": zero, **kwargs} if kwargs else {}))


def _mirror(booz, field=1, angle=1):
    """The same equilibrium with B -> field * B and phi -> angle * phi: (G, I) -> field * (angle G, I),
    iota -> angle iota, n -> angle n, and the cylindrical angle shift p -> angle p."""
    flip = lambda x: None if x is None else angle * np.asarray(x)  # noqa: E731
    return BoozerData(**{**booz.__dict__, "ixn": angle * np.asarray(booz.ixn), "iota": angle * np.asarray(booz.iota),
                         "curr_pol": field * angle * np.asarray(booz.curr_pol),
                         "curr_tor": field * np.asarray(booz.curr_tor), "lmns": flip(booz.lmns), "lmnc": flip(booz.lmnc)})


def _stack(*rows):
    """The surfaces of ``rows`` (same modes) in one ``BoozerData``."""
    shared = ("ixm", "ixn", "nfp")
    return BoozerData(**{k: v if k in shared or v is None else np.concatenate([np.asarray(getattr(b, k)) for b in rows])
                         for k, v in rows[0].__dict__.items()})


def _eps(booz, budget=None):
    return float(effective_ripple_3_2(booz, budget)[0])


def _fixture(name):
    with np.load(FIXTURES / name) as data:
        return booz_xform_to_boozerdata_jax({**{k: data[k] for k in data.files}, "mode_first": True}, mode_first=True)


def test_quasi_symmetric_fields_have_no_ripple_and_a_perturbation_scales_quadratically():
    """A single helicity (QA or QH, with a net current) gives zero: I_1 is the integral of an exact derivative
    between bounce points (Nemov et al. 1999). A perturbation of relative size lambda gives lambda^2."""
    base = _eps(_torus([(1, 0, -0.1), (1, NFP, -0.02)]))
    for modes, current in (([(1, 0, -0.1)], 0.0), ([(1, NFP, -0.1)], 0.3)):
        assert _eps(_torus(modes, current=current)) < 1e-8 * base
    values = [_eps(_torus([(1, 0, -0.1), (1, NFP, -0.005 * lam)])) / lam**2 for lam in (1, 2)]
    np.testing.assert_allclose(values[1], values[0], rtol=0.05)


def test_value_is_invariant_to_angle_shifts_and_field_scale():
    modes = [(1, 0, -0.1), (1, NFP, -0.03), (2, NFP, 0.01)]
    reference = _eps(_torus(modes, current=0.2))
    np.testing.assert_allclose(_eps(_torus(modes, current=0.2, shift=(0.7, 0.4))), reference, rtol=2e-2)
    scaled = _torus(modes, current=0.2)
    scaled = BoozerData(**{**scaled.__dict__, "bmnc": 2.5 * scaled.bmnc, "curr_pol": 2.5 * scaled.curr_pol,
                           "curr_tor": 2.5 * scaled.curr_tor})
    np.testing.assert_allclose(_eps(scaled), reference, rtol=1e-6)


def test_value_is_independent_of_the_directions_of_b_and_phi():
    """B -> -B and phi -> -phi give the same field (booz_xform files store either sign of G + iota I; W7-X has G < 0).
    B -> -B leaves every bounce integral unchanged.  phi -> -phi maps the line at alpha of a stellarator-symmetric
    field onto the line at -alpha, which is in the line set, so the value is the same to round-off; a non-symmetric
    field is sampled on other lines and agrees to the discretization.  The sign may change from surface to surface;
    a surface with G + iota I = 0 has no Boozer Jacobian and gives NaN.  An axisymmetric field has no ripple."""
    modes = [(1, 0, -0.1), (1, NFP, -0.03), (2, NFP, 0.01)]
    asym = _torus(modes, current=0.2, shift=(0.7, 0.4))
    asym = BoozerData(**{**asym.__dict__, "bmns": asym.bmns + 0.01 * (asym.ixm == 2)})
    cases = ((_torus(modes, current=0.2), 1e-10), (_torus([(1, 0, -0.1), (1, 1, -0.03)], current=0.2, nfp=1), 1e-10),
             (asym, 2e-2))
    for booz, rtol in cases:
        singular = BoozerData(**{**booz.__dict__, "curr_pol": 0 * booz.curr_pol, "curr_tor": 0 * booz.curr_tor})
        value, minus_b, nan = np.asarray(effective_ripple_3_2(_stack(booz, _mirror(booz, field=-1), singular)))
        assert value > 0 and np.isnan(nan)
        np.testing.assert_allclose(minus_b, value, rtol=1e-12)
        np.testing.assert_allclose(effective_ripple_3_2(_stack(_mirror(booz, angle=-1), _mirror(booz, -1, -1))),
                                   [value, value], rtol=rtol)
    tokamak = _torus([(1, 0, -0.1)], current=0.2, nfp=1)
    assert np.all(np.abs(effective_ripple_3_2(_stack(tokamak, _mirror(tokamak, field=-1)))) < 1e-10)


def test_matches_fortran_xneo_neo_jax_and_desc_and_converges_in_the_budget():
    """QI spectrum (nfp 4, iota ~ -1.3, finite beta): xneo (128 x 128, 96 particles, 80 steps per period,
    acc_req 1e-3; NaN at the third surface, where the 64 x 64 run gives 4.5405e-4) and NEO_JAX at that
    resolution.  Vacuum nfp-2 ellipse: xneo (NaN at s = 0.25, so its 64 x 64 run's 1.1828e-2) and DESC
    (L=16, M=12, Y_B=192, 100 transits).  DESC differs by 30% on the QI spectrum because the equilibrium it fits
    is not in force balance (``docs/validation.rst``), so it is compared on the ellipse only."""
    qi = _fixture("boozer_nfp4_QI_finite_beta.npz")
    values, minus_b = np.split(np.asarray(effective_ripple_3_2(_stack(qi, _mirror(qi, field=-1)))), 2)
    np.testing.assert_allclose(minus_b, values, rtol=1e-12)
    np.testing.assert_allclose(values, [5.1933e-4, 4.7918e-4, 4.5405e-4], rtol=0.03)
    np.testing.assert_allclose(values, [5.2224e-4, 4.7922e-4, 4.5097e-4], rtol=0.03)
    ref = np.asarray(effective_ripple_3_2(qi, RippleBudget(48, 6, 6, 48, 8, 64)))
    np.testing.assert_allclose(ref[1], 4.7918e-4, rtol=3e-3)
    np.testing.assert_allclose(values, ref, rtol=0.01)
    ellipse = np.asarray(effective_ripple_3_2(_fixture("boozer_ellipse_nfp2.npz")))
    np.testing.assert_allclose(ellipse, [1.1828e-2, 1.6702e-2, 2.1461e-2], rtol=0.02)
    np.testing.assert_allclose(ellipse, [1.2128e-2, 1.6863e-2, 2.1762e-2], rtol=0.03)


def test_one_period_fields_with_short_toroidal_structure_are_resolved_by_default():
    """A mirror field of one period whose small ripple comes from harmonics n = 6 to 9.  The default is within 1 % of a
    budget with 3 times the nodes, 5 times the pitch levels and twice the well nodes.  The default of version 1.3.2 (16
    nodes per period, no equispaced levels) was off by 15 to 70 %, and ``ripple_convergence`` shows that."""
    fine = RippleBudget(nodes_per_period=288, n_pitch=12, n_well=128, n_panel=32)
    old = RippleBudget(nodes_per_period=16, n_pitch=4, n_well=32, n_panel=0, max_critical=24)
    for modes in ([(0, 1, 0.15), (1, 6, 0.01), (2, 9, 0.006)], [(0, 1, 0.15), (1, 0, -0.002), (1, 8, 0.01)]):
        booz = _torus(modes, iota=0.41, nfp=1)
        want = _eps(booz, fine) ** (2 / 3)
        np.testing.assert_allclose(_eps(booz) ** (2 / 3), want, rtol=0.01)
        assert abs(_eps(booz, old) ** (2 / 3) / want - 1) > 0.1
        assert ripple_convergence(booz)[1][0] < 0.05
        with pytest.warns(RuntimeWarning, match=r"not converged on rows \[0\]"):
            assert ripple_convergence(booz, old)[1][0] > 0.05


def test_value_and_iota_derivative_do_not_depend_on_the_line_length():
    """The window weights of the copies of a well in all field periods sum to a constant, so with enough lines 2, 3 and 6
    transits give the same value and derivative with respect to iota.  The default is within 1 % and 10 % of them."""
    booz = _torus([(0, 1, 0.15), (1, 0, -0.03), (1, 6, 0.01), (2, 9, 0.006)], iota=0.41, nfp=1)
    f = jax.value_and_grad(lambda i, b: effective_ripple_3_2(BoozerData(**{**booz.__dict__, "iota": i}), b)[0] ** (2 / 3))
    iota = jax.numpy.asarray(booz.iota, float)
    want, *other = [f(iota, RippleBudget(n_lines=192, n_transits=t)) for t in (3, 2, 6)]
    for value, slope in other:
        np.testing.assert_allclose(value, want[0], rtol=1e-3)
        np.testing.assert_allclose(slope, want[1], rtol=0.05)
    value, slope = f(iota, RippleBudget())
    np.testing.assert_allclose(value, want[0], rtol=0.01)
    np.testing.assert_allclose(slope, want[1], rtol=0.1)


def test_convergence_check_accepts_a_field_without_ripple():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ripple_convergence(_torus([(1, 0, -0.1)], current=0.2, nfp=1), RippleBudget(n_lines=4))[1][0] < 0.05


def test_gradient_forward_reverse_and_finite_difference_agree():
    """For either direction of B: the derivative along a direction mirrored with the field is the same."""
    modes = [(1, 0, -0.1), (1, NFP, -0.03), (2, NFP, 0.01)]
    budget = RippleBudget(n_lines=16, n_well=32)
    seen = []
    for sign in (1, -1):
        booz = _mirror(_torus(modes, current=0.2), field=sign)

        def f(a, iota, current):
            return effective_ripple_3_2(BoozerData(**{**booz.__dict__, "bmnc": a[None], "iota": iota[None], "curr_tor": current[None]}), budget)[0]

        x0 = (jax.numpy.asarray(booz.bmnc[0]), jax.numpy.asarray(0.41), jax.numpy.asarray(sign * 0.2))
        grads = jax.jit(jax.grad(f, argnums=(0, 1, 2)))(*x0)
        direction = (jax.numpy.asarray(np.random.default_rng(1).normal(size=x0[0].size)) * 1e-2, 1.0, sign * 1.0)
        forward = jax.jvp(f, x0, direction)[1]
        reverse = sum(float(np.vdot(g, t)) for g, t in zip(grads, direction))
        np.testing.assert_allclose(forward, reverse, rtol=1e-9)
        h = 1e-6          # the quadrature has weak kinks where two pitch levels cross
        central = (f(*[x + h * t for x, t in zip(x0, direction)]) - f(*[x - h * t for x, t in zip(x0, direction)])) / (2 * h)
        np.testing.assert_allclose(central, reverse, rtol=1e-4)
        seen.append(reverse)
    np.testing.assert_allclose(seen[1], seen[0], rtol=1e-10)
