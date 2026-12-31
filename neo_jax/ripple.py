r"""Effective ripple ``epsilon_eff`` (1/nu regime) from Nemov's bounce integrals: the differentiable path.

The 1/nu flux of a stellarator is proportional to :math:`\epsilon_\mathrm{eff}^{3/2}`
(Nemov et al., Phys. Plasmas 6, 4622 (1999); in the form of Unalmis et al.,
J. Plasma Phys. 92(3), 2026, eq. 2.12, as in ``desc.compute._neoclassical``):

.. math::

   \epsilon_\mathrm{eff}^{3/2} = \frac{\pi R_0^2 B_0^2}
   {4\sqrt2\,\langle|\nabla\psi|\rangle^2 V'}
   \Big\langle \int_{B_{\min}}^{B_{\max}} \frac{\mathrm d b}{b^3}
   \sum_\mathrm{wells} \frac{I_1^2}{I_2}\Big\rangle_\text{per toroidal transit},

.. math::

   I_1 = \int\!\mathrm d\ell\,\frac{\sqrt{1-B/b}}{B}\Big(\frac{4b}{B}-1\Big)
   |\nabla\psi|\kappa_g,\qquad
   I_2 = \int\!\mathrm d\ell\,\frac{\sqrt{1-B/b}}{B},

with :math:`b = 1/\lambda`, :math:`B_0 = B_{\max}` of the surface (the NEO default
``ref_swi = 2``), :math:`R_0 = R_{00}` of the surface and :math:`\psi = \Phi/2\pi`.
In Boozer coordinates :math:`\mathrm d\ell/B = |G+\iota I|\,\mathrm d\varphi/B^2` and
:math:`|\nabla\psi|\kappa_g = (G\,\partial_\theta B - I\,\partial_\varphi B)/(G+\iota I)`
(grad-B curvature), so the integrals need only the Boozer spectrum of ``|B|``
with ``iota``, ``G``, ``I``; ``<|grad psi|>`` and ``V' = 4 pi^2 <sqrt(g)>`` follow
from the Boozer ``R, Z`` and angle shift.

Algorithm.  ``n_lines`` field lines :math:`\theta=\alpha+\iota\varphi` start the
wells over ``n_transits`` toroidal transits (a well belongs to the line whose window
holds its first bounce point, so no well is clipped; each line is extended by
``n_extension`` transits to close it).  ``|B|`` along a line is a Hermite cubic on
``nodes_per_period`` nodes per field period, split at its stationary points into monotone
pieces: bounce points and the critical values of ``|B|`` (where wells merge)
are exact roots, and the ``b`` integral runs between the critical values of each
line and a few equispaced levels with a Gauss rule on analytic pieces.  Each well uses a Gauss rule in the
variable ``u`` of :math:`\varphi=\varphi_m+\Delta\varphi\sin u`, which removes the
square-root behaviour at the bounce points.  Smooth window weights on the
first and last bounce points make the value a continuous function of the
equilibrium, so forward and reverse mode agree with finite differences.

The Fortran-faithful field-line integrator of :mod:`neo_jax.driver` remains the reference
(parity with ``xneo``, rational-surface correction); it cannot be differentiated in reverse
mode.  This module is the path for optimization, with the same value to 0.1 to 3% against it
and against ``xneo`` and DESC (``docs/validation.rst``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np

import jax
import jax.numpy as jnp

from .data_models import BoozerData

__all__ = ["RippleBudget", "effective_ripple_3_2", "ripple_convergence", "size_budget"]


@dataclass(frozen=True)
class RippleBudget:
    """Resolution of the bounce integrals.  The defaults hold ``epsilon_eff`` to 5% on the QA, QH and QI fields with 1 to
    5 periods of ``docs/validation.rst``; :func:`ripple_convergence` checks another field.

    ``n_lines`` field lines start the wells over ``n_transits`` toroidal transits of the
    window and are extended by ``n_extension`` transits that close them.  More lines, not longer ones, converge the
    derivative with respect to iota, and longer ones hold longer wells and need more ``n_well``;
    ``nodes_per_period`` Hermite nodes per field period (default 32, or more to give 96 per toroidal turn: a field with
    one or two periods has as much toroidal structure per turn as one with four); ``n_pitch`` Gauss nodes per
    interval between critical values of ``|B|`` and ``n_panel`` equispaced levels; ``n_well`` Gauss nodes per well;
    ``n_surface`` points per direction for ``B_max``, ``<|grad psi|>`` and ``V'``.
    ``max_wells`` (default ``2 nfp n_transits + 4``, raised to the field on concrete data by
    :func:`size_budget`) caps the wells that start at one pitch (more returns NaN); ``max_critical``
    (default ``7 nfp (n_transits + n_extension)``, at least 64) caps the critical values per line, thinned evenly
    in rank beyond it. ``line_batch`` lines are
    evaluated together (a speed against memory trade: 1.4x on rotating ellipses, 1.5x more memory).
    For several fields use ``jax.lax.map``: ``jax.vmap`` also evaluates the empty pitch intervals.
    """

    n_lines: int = 48
    n_transits: int = 3
    n_extension: int = 3
    nodes_per_period: int | None = None
    n_pitch: int = 2
    n_well: int = 64
    n_surface: int = 64
    max_wells: int | None = None
    max_critical: int | None = None
    line_batch: int = 1
    n_panel: int = 16              # equispaced levels added to the critical values


_ROOT_ITERS = 8
_PITCH_BATCH = 32


def _gl(n, a=0.0, b=1.0):
    x, w = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * 0.5 * (x + 1), 0.5 * (b - a) * w


def _series(amp, xm, xn, theta, phi, order=1):
    """Re sum amp*exp(i(m theta - n phi)) and its theta/phi derivatives (amp = c - i s)."""
    z = amp * jnp.exp(1j * (xm * theta[..., None] - xn * phi[..., None]))
    f, ft, fp = z.real.sum(-1), -(xm * z.imag).sum(-1), (xn * z.imag).sum(-1)
    if order == 1:
        return f, ft, fp
    return (f, ft, fp, -(xm**2 * z.real).sum(-1), (xm * xn * z.real).sum(-1), -(xn**2 * z.real).sum(-1))


def _peval(c, t):
    return c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))


def _pder(c, t):
    return c[..., 1] + t * (2 * c[..., 2] + 3 * t * c[..., 3])


def _cubic(y, dy, h):
    """Power-basis coefficients (N, 4) of the Hermite cubic of each node interval, t in [0, 1]."""
    m0, m1, d = dy[:-1] * h, dy[1:] * h, y[1:] - y[:-1]
    return jnp.stack([y[:-1], m0, 3 * d - 2 * m0 - m1, m0 + m1 - 2 * d], -1)


def _stationary(c):
    """Sorted interior roots of p'(t) for cubics c (..., 4); absent roots sit at t = 1."""
    a, bq, cq = 3 * c[..., 3], 2 * c[..., 2], c[..., 1]
    disc = bq * bq - 4 * a * cq
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    q = -0.5 * (bq + jnp.where(bq >= 0, sq, -sq))
    quad = jnp.abs(a) > 1e-300
    r1 = jnp.where(quad, q / jnp.where(quad, a, 1.0), -cq / jnp.where(bq == 0, 1.0, bq))
    r2 = jnp.where(jnp.abs(q) > 1e-300, cq / jnp.where(jnp.abs(q) > 1e-300, q, 1.0), 2.0)
    r1 = jnp.where((r1 > 0) & (r1 < 1) & (disc > 0), r1, 1.0)
    r2 = jnp.where((r2 > 0) & (r2 < 1) & (disc > 0) & quad, r2, 1.0)
    return jnp.minimum(r1, r2), jnp.maximum(r1, r2)


def _root(c, b, lo, hi):
    """Root of p(t) - b on the monotone stretch [lo, hi].

    Start from the quadratic Taylor root at the end with the smaller residual (this puts the start inside the
    quadratic-convergence basin even next to a stationary end, where a midpoint start degrades to bisection),
    then safeguarded Newton (bisection when a step leaves the bracket), then one differentiable Newton step
    (the exact implicit derivative).
    """
    f = lambda t: _peval(c, t) - b  # noqa: E731
    f_lo, f_hi = f(lo), f(hi)
    te = jnp.where(jnp.abs(f_hi) < jnp.abs(f_lo), hi, lo)
    fe, d1, d2 = f(te), _pder(c, te), 2 * c[..., 2] + 6 * c[..., 3] * te
    stationary_end = jnp.abs(d1) <= 1e-8 * jnp.sqrt(jnp.abs(d2 * fe))     # the root lies on the interior side
    side = jnp.where(stationary_end, -jnp.sign(0.5 * (lo + hi) - te) * jnp.sign(fe), jnp.sign(d1))
    den = d1 + side * jnp.sqrt(jnp.maximum(d1 * d1 - 2 * d2 * fe, 0.0))
    t0 = jnp.clip(te - 2 * fe / jnp.where(den == 0, 1e-300, den), lo, hi)
    s0 = jnp.sign(f_lo)

    def step(carry, _):
        lo_, hi_, t = carry
        p = f(t)
        same = jnp.sign(p) == s0
        lo_, hi_ = jnp.where(same, t, lo_), jnp.where(same, hi_, t)
        q = _pder(c, t)
        tn = t - p / jnp.where(q == 0, 1e-300, q)
        inside = (tn >= jnp.minimum(lo_, hi_)) & (tn <= jnp.maximum(lo_, hi_))
        return (lo_, hi_, jnp.where(inside, tn, 0.5 * (lo_ + hi_))), None

    t = jax.lax.stop_gradient(jax.lax.scan(step, (lo, hi, t0), None, length=_ROOT_ITERS)[0][2])
    q = _pder(c, t)
    return t - f(t) / jnp.where(jnp.abs(q) < 1e-14, 1e-14, q)


_root_v = jax.vmap(_root, in_axes=(0, None, 0, 0))


def _nodes(nfp, budget):
    """Nodes per field period: at least 32, and at least 96 per toroidal turn."""
    return budget.nodes_per_period or max(32, -(-96 // nfp))


def _smooth_step(x):
    y = jnp.clip(x, 0.0, 1.0)
    return y * y * (3 - 2 * y)


def _wells(cB, cQ, pcs, h, b, GI, nstart, ramp, nwell, nquad):
    """``sum_wells window * I1^2/I2`` of one line at pitch ``b``; also the number of starts beyond ``nwell``."""
    n = cB.shape[0]
    iv, t0, t1, v0 = pcs
    m = iv.shape[0]
    pos = jnp.concatenate([v0, _peval(cB[-1], 1.0)[None]]) >= b
    down = pos[:-1] & ~pos[1:] & (iv < nstart)                   # first bounce point inside the window
    up = ~pos[:-1] & pos[1:]
    d = jnp.nonzero(down, size=nwell, fill_value=m)[0]
    ups = jnp.nonzero(up, size=m // 2 + 1, fill_value=m)[0]
    u = ups[jnp.minimum(jnp.searchsorted(ups, d), m // 2)]      # the next up-crossing closes the well
    valid = (d < m) & (u < m)
    d, u = jnp.minimum(d, m - 1), jnp.minimum(u, m - 1)
    r1 = (iv[d] + _root_v(cB[iv[d]], b, t0[d], t1[d])) * h
    r2 = (iv[u] + _root_v(cB[iv[u]], b, t0[u], t1[u])) * h
    x, w = _gl(nquad, -1.0, 1.0)
    ang = 0.5 * jnp.pi * x
    mid, half = jnp.where(valid, 0.5 * (r1 + r2), 0.0), jnp.where(valid, 0.5 * (r2 - r1), 0.0)
    phi = mid[:, None] + half[:, None] * jnp.sin(ang)
    wq = half[:, None] * 0.5 * jnp.pi * jnp.cos(ang) * w
    idx = jnp.clip(jnp.floor(phi / h).astype(int), 0, n - 1)
    t = phi / h - idx
    Bq, Qq = _peval(cB[idx], t), _peval(cQ[idx], t)
    x2 = 1 - Bq / b
    rad = jnp.where(x2 > 0, jnp.sqrt(jnp.where(x2 > 0, x2, 1.0)), 0.0)
    I1 = (wq * rad * (4 * b / Bq - 1) * Qq / Bq**2).sum(-1)
    I2 = GI * (wq * rad / Bq**2).sum(-1)
    ok = valid & (I2 > 1e-30)
    win = (_smooth_step(r1 / ramp) * _smooth_step((nstart * h - r1) / ramp)
           * _smooth_step((n * h - r2) / (0.5 * (n - nstart) * h)))
    return jnp.where(ok, win * I1**2 / jnp.where(ok, I2, 1.0), 0.0).sum(), down.sum() > nwell


def _surface(amp, xm, xn, iota, cur, G, nfp, bud):
    """``epsilon_eff^(3/2)`` of one Boozer surface; NaN if more wells start than fit in one pitch node."""
    nturn, nper, nquad, nsurf = bud.n_transits, _nodes(nfp, bud), bud.n_well, bud.n_surface
    n = nfp * (nturn + bud.n_extension) * nper
    nstart = nfp * nturn * nper
    L, h = 2 * jnp.pi * nturn, 2 * jnp.pi * (nturn + bud.n_extension) / n
    # a ramp of whole periods, at least a quarter of the window: the weights of the copies of a well then sum to a constant
    ramp = -(-nfp * nturn // 4) / (nfp * nturn)
    nwell = bud.max_wells or 2 * nfp * nturn + 4
    ncrit = bud.max_critical or max(64, 7 * nfp * (nturn + bud.n_extension))
    GI = jnp.abs(G + iota * cur)                    # its sign flips with B -> -B or phi -> -phi
    # surface quantities on a (theta, field period) grid
    th = jnp.arange(nsurf) * 2 * jnp.pi / nsurf
    TH, PH = jnp.meshgrid(th, th / nfp, indexing="ij")
    B = _series(amp["B"], xm, xn, TH, PH)[0]
    R, Rt, Rp = _series(amp["R"], xm, xn, TH, PH)
    _, Zt, Zp = _series(amp["Z"], xm, xn, TH, PH)
    _, pt, pp = _series(amp["p"], xm, xn, TH, PH)       # cylindrical angle = phi_B + p
    dS = jnp.linalg.norm(jnp.cross(jnp.stack([Rt, R * pt, Zt]), jnp.stack([Rp, R * (1 + pp), Zp]), axis=0), axis=0)
    sqrtg = GI / B**2
    gradpsi, Vp = dS.mean() / sqrtg.mean(), 4 * jnp.pi**2 * sqrtg.mean()
    R0 = amp["R"][np.flatnonzero((xm == 0) & (xn == 0))[0]].real
    pitch, wpitch = _gl(bud.n_pitch)
    sg, dsg = pitch * pitch * (3 - 2 * pitch), 6 * pitch * (1 - pitch)   # nodes cluster at the interval ends
    phi = jnp.arange(n + 1) * h
    unif = jnp.arange(1, bud.n_panel + 1) / (bud.n_panel + 1)

    def line(alpha):
        Bn, Bt, Bp, Btt, Btp, Bpp = _series(amp["B"], xm, xn, alpha + iota * phi, phi, order=2)
        Qn, dBn = G * Bt - cur * Bp, Bp + iota * Bt
        dQn = G * (Btp + iota * Btt) - cur * (Bpp + iota * Btp)
        cB, cQ = _cubic(Bn, dBn, h), _cubic(Qn, dQn, h)
        ta, tb = _stationary(cB)
        brk = jnp.stack([jnp.zeros(n), ta, tb, jnp.ones(n)], -1)
        iv = jnp.repeat(jnp.arange(n), 3)
        t0, t1 = brk[:, :3].ravel(), brk[:, 1:].ravel()
        pcs = (iv, t0, t1, _peval(cB[iv], t0))
        # critical values of B: the stationary points (envelope theorem: t carries no derivative)
        cand = jnp.concatenate([jnp.where(ta < 1, _peval(cB, jax.lax.stop_gradient(ta)), jnp.nan),
                                jnp.where(tb < 1, _peval(cB, jax.lax.stop_gradient(tb)), jnp.nan)])
        top, ncand = Bn.max(), (~jnp.isnan(cand)).sum()
        cs = jnp.sort(jnp.where(jnp.isnan(cand), top, cand))
        # keep every critical value, or ncrit of them evenly spread in rank when a nearly flat |B| has more
        pick = jnp.where(ncand > ncrit, jnp.round(jnp.linspace(0.0, 1.0, ncrit) * (ncand - 1)), jnp.arange(ncrit)).astype(int)
        low = jnp.minimum(Bn.min(), cs[0])
        crit = jnp.sort(jnp.concatenate([cs[jnp.minimum(pick, cand.size - 1)], Bn[:1], Bn[-1:], top[None], low + (top - low) * unif]))
        lo, hi = crit[:-1], crit[1:]
        bq = (lo[:, None] + (hi - lo)[:, None] * sg).ravel()
        wb = ((hi - lo)[:, None] * dsg * wpitch).ravel()
        # unused slots repeat the top level, so their empty intervals come last: batches of these only are skipped
        wells = jax.vmap(lambda b: _wells(cB, cQ, pcs, h, b, GI, nstart, ramp * L, nwell, nquad))
        skip = lambda b: (jnp.zeros(b.shape), jnp.zeros(b.shape, bool))
        fill = lambda a, v: jnp.concatenate([a, jnp.full(-a.size % _PITCH_BATCH, v)]).reshape(-1, _PITCH_BATCH)
        val, over = jax.lax.map(lambda x: jax.lax.cond(x[1].any(), wells, skip, x[0]), (fill(bq, 1.0), fill(wb, 0.0) > 0))
        return (wb * val.ravel()[:bq.size] / bq**3).sum() * 2 * jnp.pi / (L * (1 - ramp)), over.any()

    alpha = (jnp.arange(bud.n_lines) + 0.5) * 2 * jnp.pi / bud.n_lines
    S, over = jax.lax.map(jax.checkpoint(line), alpha, **({"batch_size": bud.line_batch} if bud.line_batch > 1 else {}))
    eps = (jnp.pi * R0)**2 * B.max()**2 / (4 * jnp.sqrt(2.0) * gradpsi**2 * Vp) * S.mean()
    return jnp.where(over.any(), jnp.nan, eps)



def _value(x):
    """``x`` as numpy, through the primal of a ``grad``/``jvp`` tracer; ``None`` under ``jit``."""
    try:
        return np.asarray(x)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        try:
            from jax._src.core import to_concrete_value
        except ImportError:
            return None
        v = to_concrete_value(x)
        return None if v is None else np.asarray(v)


@jax.jit
def _piece_ends(amp, xm, xn, iota, alpha, phi):
    """``|B|`` at the ends of the monotone pieces of the kernels' Hermite lines, (row, line, piece + 1)."""
    h, n = phi[1], phi.shape[0] - 1

    def line(a, c, io):
        Bn, Bt, Bp = _series(c, xm, xn, a + io * phi, phi)
        cB = _cubic(Bn, Bp + io * Bt, h)
        return jnp.append(_peval(cB[:, None], jnp.stack([jnp.zeros(n), *_stationary(cB)], -1)).ravel(), Bn[-1])

    return jax.lax.map(lambda r: jax.vmap(line, (0, None, None))(alpha, *r), (amp, iota))


def size_budget(booz: BoozerData, budget):
    """``budget`` (a :class:`RippleBudget` or :class:`~neo_jax.fastion.FastIonBudget`) with an unset ``max_wells``
    raised, where the concrete field needs it, to the most wells of the Hermite ``|B|`` that start in the window of
    one of its lines at any one pitch, so no pitch overflows (the value is unchanged: empty slots add nothing).  A
    ``max_wells`` set below that count raises ``ValueError``.  Under ``jax.grad``/``jvp`` outside ``jit`` the count
    uses the primal values; under ``jit`` nothing can be counted and ``budget`` is returned as it is, so call it on
    concrete data before ``jax.jit``."""
    amp, iota = _value(booz.bmnc), _value(booz.iota)
    if amp is None or iota is None or (booz.bmns is not None and _value(booz.bmns) is None):
        return budget
    amp = amp - 1j * (0 if booz.bmns is None else _value(booz.bmns))
    nfp, nturn = int(booz.nfp), budget.n_transits
    nper = _nodes(nfp, budget)
    n = nfp * (nturn + budget.n_extension) * nper
    h = 2 * np.pi * (nturn + budget.n_extension) / n
    alpha = (np.arange(budget.n_lines) + 0.5) * 2 * np.pi / budget.n_lines
    v = _piece_ends(jnp.asarray(amp), np.asarray(booz.ixm, float), np.asarray(booz.ixn, float), jnp.asarray(iota),
                    alpha, np.arange(n + 1) * h)
    wells = 0
    for p in np.asarray(v).reshape(-1, v.shape[-1])[:, :3 * nfp * nturn * nper + 1]:
        hi, lo = p[:-1], p[1:]          # a well starts at pitch b on a falling piece with lo < b <= hi
        hi, lo = np.sort(hi[hi > lo]), np.sort(lo[hi > lo])
        wells = max(wells, int((np.searchsorted(lo, hi) - np.searchsorted(hi, hi)).max(initial=0)))
    if budget.max_wells is not None and budget.max_wells < wells:
        raise ValueError(f"max_wells = {budget.max_wells} is below the {wells} wells that start on a field line "
                         "at one pitch; raise it or leave it unset")
    default = 2 * nfp * nturn + 4
    return budget if budget.max_wells or wells < default else replace(budget, max_wells=4 * (wells // 4 + 1))


def effective_ripple_3_2(booz: BoozerData, budget: RippleBudget | None = None):
    r"""``epsilon_eff**(3/2)`` on every surface of ``booz`` (traceable, forward and reverse mode).

    ``booz`` is the usual :class:`~neo_jax.data_models.BoozerData` (cosine and, for an asymmetric
    equilibrium, sine spectra; ``ixm`` and ``ixn`` must be concrete arrays).  The radial dependence
    is the caller's: evaluate on the surfaces wanted, or interpolate linearly in ``s`` between
    neighbouring ones.  For the effective ripple itself use ``effective_ripple_3_2(...) ** (2 / 3)``.
    On concrete data an unset ``RippleBudget.max_wells`` is raised to the field (:func:`size_budget`); under
    a trace a surface with more wells than its slots returns NaN.
    """
    bud = size_budget(booz, budget or RippleBudget())
    rmnc = jnp.asarray(booz.rmnc)
    opt = lambda name: 0 * rmnc if getattr(booz, name) is None else jnp.asarray(getattr(booz, name))  # noqa: E731
    to_p = -2.0 * jnp.pi / booz.nfp                 # BoozerData stores NEO's p * (-nfp / 2 pi)
    amps = {"B": jnp.asarray(booz.bmnc) - 1j * opt("bmns"), "R": rmnc - 1j * opt("rmns"),
            "Z": opt("zmnc") - 1j * jnp.asarray(booz.zmns), "p": to_p * (opt("lmnc") - 1j * jnp.asarray(booz.lmns))}
    xm, xn = np.asarray(booz.ixm, float), np.asarray(booz.ixn, float)
    rows = (jnp.asarray(booz.iota), jnp.asarray(booz.curr_tor), jnp.asarray(booz.curr_pol), amps)
    return jax.lax.map(lambda a: _surface(a[3], xm, xn, a[0], a[1], a[2], int(booz.nfp), bud), rows)


def ripple_convergence(booz: BoozerData, budget: RippleBudget | None = None, rtol: float = 0.05):
    """``(epsilon_eff, change)`` on every surface: the effective ripple of ``budget`` and its change when lines, nodes, pitch
    levels, well nodes and transits are all doubled.  The change is relative, and below ``epsilon_eff = 1e-5`` it is
    relative to 1e-5.  A ``RuntimeWarning`` names the surfaces where it exceeds ``rtol`` or a value is not finite.

    Use it once for a new kind of field, on concrete data and not inside an optimization: it takes the time of about
    10 evaluations, and compiles both budgets."""
    bud = budget or RippleBudget()
    fine = replace(bud, n_lines=2 * bud.n_lines, nodes_per_period=2 * _nodes(int(booz.nfp), bud), n_pitch=2 * bud.n_pitch,
                   n_well=2 * bud.n_well, n_transits=2 * bud.n_transits, max_wells=None, max_critical=None)
    eps, ref = (np.asarray(effective_ripple_3_2(booz, b)) ** (2 / 3) for b in (bud, fine))
    change = np.abs(eps - ref) / np.maximum(ref, 1e-5)
    bad = np.flatnonzero(~(change <= rtol))
    if bad.size:
        warnings.warn(f"the effective ripple is not converged on rows {bad.tolist()}: it changes by up to "
                      f"{100 * np.max(change[bad]):.2g} % under a doubled budget (limit {100 * rtol:g} %). Raise RippleBudget",
                      RuntimeWarning, stacklevel=2)
    return eps, change
