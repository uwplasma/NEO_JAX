r"""Fast-ion proxies :math:`\Gamma_c` and :math:`\Gamma_\alpha` from the Boozer spectrum of ``|B|``.

Both are built from the bounce-averaged drifts of trapped particles, which are derivatives of the
second adiabatic invariant :math:`J(s,\alpha,\lambda)=\oint v_\parallel\,\mathrm dl`
(Nemov et al., Phys. Plasmas 15, 052501 (2008); Velasco et al., Nucl. Fusion 61, 116059 (2021),
eqs. 14-16 and 25).  In Boozer coordinates :math:`\mathrm dl=(G+\iota I)\,\mathrm d\varphi/B` and a
field line is :math:`\theta=\alpha+\iota\varphi`, so with :math:`w=(1-\lambda B/2)/\sqrt{1-\lambda B}`
and :math:`\hat G=G+\iota I`

.. math::

   \partial_\alpha J=-\hat G\int w\,\frac{\partial_\theta B}{B^2}\,\mathrm d\varphi,\qquad
   \partial_s J=\hat G'\int\frac{\sqrt{1-\lambda B}}{B}\,\mathrm d\varphi
   -\hat G\int w\,\frac{\partial_sB+\iota'(\varphi-\varphi_c)\,\partial_\theta B}{B^2}\,\mathrm d\varphi ,

and :math:`\gamma_c^*=(2/\pi)\arctan(\partial_\alpha J/|\partial_sJ|)`.  Only the Boozer spectrum of
``|B|`` on five neighbouring surfaces (a quartic fit gives :math:`\partial_sB`, :math:`\iota'`,
:math:`\hat G'`), ``iota``, ``G``, ``I`` and ``nfp`` enter: no :math:`\lambda`-angle, metric or pointwise
tangency factor.  The shear term :math:`\iota'\varphi\,\partial_\theta B` is secular along a line; it is
referenced to the midpoint :math:`\varphi_c` of each well, i.e. the derivative is taken at fixed
position of the well on the surface, which keeps it bounded and independent of the line length.

The bounce machinery is that of :mod:`neo_jax.ripple` (Hermite cubics along Boozer lines, exact
monotone-piece roots, pitch panels between the critical values of ``|B|``, sine-mapped well Gauss rule,
smooth window weights); only the integrands differ.  ``Gamma_alpha`` follows Velasco et al.
section 4.2 (ripple wells ignored): an orbit is lost when its precession meets an outward
superbanana (``gamma* > 0.2``) before an inward one.  Each well is an event at its own poloidal position
``theta = alpha + iota phi_mid`` (continuous: a period label would jump by ``2 pi iota / nfp`` when a well
midpoint crosses a period boundary), present with its smooth window weight and outward or inward through smoothstep
thresholds of half-width ``threshold_width`` around ``gamma* = 0.2`` (zero for ``|gamma*| < 0.2 - width``, so an
omnigenous field loses nothing).  Events are deposited with cubic B-spline weights on a periodic ``alpha`` grid as
event mass per line and transit (in units where 16 lines of 4 transits have weight one per event, so that ``hazard``
does not depend on the sampling), and a bin of mass ``m`` is crossed with probability ``exp(-hazard m)``; the probability that the first
event met going up or down in ``alpha`` is outward follows from the competing hazards (the continuous form of a
first-passage sweep), and each well mixes the two directions with its own smooth precession direction.  Averaging
``gamma*`` per bin before the threshold, as an earlier version did, made any sliver of a well a full-strength event
and the value jumped by 5-10 % between field steps of 1e-4.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .data_models import BoozerData
from .ripple import _critical_slots, _cubic, _extrema, _gl, _pder, _peval, _root_v, _series, _smooth_step, _stationary, size_budget

__all__ = ["FastIonBudget", "fast_ion_proxies"]

_GAMMA_TH = 0.2


@dataclass(frozen=True)
class FastIonBudget:
    """Resolution: ``n_lines`` lines of ``n_transits`` transits (+ ``n_extension`` to close wells),
    ``nodes_per_period`` Hermite nodes per field period, ``n_pitch`` Gauss nodes on each of the
    critical-value panels and of ``n_panel`` extra equispaced panels, ``n_well`` nodes on each piece of a well,
    ``n_level`` shared pitch levels and ``threshold_width`` for ``Gamma_alpha``; ``pitch_batch`` pitch values
    of a line are evaluated together (bounds the memory of the well arrays); ``max_wells`` as in
    :class:`~neo_jax.ripple.RippleBudget`; ``max_critical`` (default ``7 nfp (n_transits + n_extension)``, at least 64)
    caps the extrema of ``|B|`` on a line at which the wells are cut and which bound the pitch panels (of more, the minima
    are not cut and the panels leave out levels that nearly coincide, with a warning)."""

    n_lines: int = 16
    n_transits: int = 4
    n_extension: int = 3
    nodes_per_period: int = 24
    n_pitch: int = 4
    n_panel: int = 48
    n_well: int = 64               # Gauss nodes between two extrema of |B|
    n_level: int = 32              # uniform pitch panels of Gamma_alpha (besides the critical levels)
    n_pitch_alpha: int = 4
    n_dense_alpha: int = 16
    n_bin: int = 32                # alpha bins of the Gamma_alpha maps
    n_surface: int = 64
    n_dense: int = 128
    n_fit: int = 5                 # rows of the radial polynomial fit (3: central differences)
    max_wells: int | None = None
    max_critical: int | None = None
    hazard: float = 5.0            # event survival exp(-hazard m), m per 16 lines of 4 transits: a full well in the way blocks with e^-5
    threshold_width: float = 0.2   # half-width in gamma* of the smoothstep around 0.2; wider gives Gamma_alpha > 0 at gamma* = 0
    rho_units: bool = False        # ratio in (rho, alpha) instead of Velasco's (s, alpha); for cross-checks
    pitch_batch: int = 128


def _warn_slots(extrema, maxima, ncrit):
    if extrema <= ncrit:
        return
    if maxima > ncrit:
        effect = (f"{maxima} of them maxima. The result is unreliable: parts of the wells are not integrated accurately, and "
                  "the proxies can be off by tens of percent.")
    else:
        effect = "so some pitch levels are left out. The values change little, but their gradients are unreliable."
    warnings.warn(f"fast_ion_proxies: a field line has {extrema} extrema of |B|, more than max_critical = {ncrit}, {effect} "
                  f"Set FastIonBudget(max_critical={extrema}) or more, or call neo_jax.size_budget before jax.jit.",
                  RuntimeWarning, stacklevel=2)


def _peak(cB, t):
    """Whether ``|B|`` curves down at the points ``t`` (N, 3) of the cells."""
    return cB[:, None, 2] + 3 * cB[:, None, 3] * t < 0


def _cuts(cB, ta, tb, h, size):
    """The ``size + 1`` pieces of one line between its extrema of ``|B|``: left end, right end and lowest ``|B|``, padded
    with empty pieces at the far end of the line.  Of more than ``size`` extrema the maxima are kept, the highest first: a
    cut at a minimum only adds nodes."""
    n = cB.shape[0]
    t = jnp.stack([jnp.zeros_like(ta), ta, tb], -1)
    B = _peval(cB[:, None], t)
    rank, k = jax.lax.top_k(jnp.where(_extrema(cB, ta, tb), jnp.where(_peak(cB, t), B, -B), -jnp.inf).ravel(), size)
    k = jnp.sort(jnp.where(rank > -jnp.inf, k, 3 * n))
    ends = jnp.append(B.ravel(), _peval(cB[-1], 1.0))
    low = lambda side: jax.ops.segment_min(ends, jnp.searchsorted(k, jnp.arange(3 * n + 1), side=side), size + 1)
    low = jax.lax.stop_gradient(jnp.minimum(low("left"), low("right")))      # an extremum belongs to both of its pieces
    used, k = k < 3 * n, jnp.minimum(k, 3 * n - 1)
    c, t = cB[k // 3], jax.lax.stop_gradient(t.ravel()[k])
    slope, curv = _pder(c, t), 2 * c[:, 2] + 6 * c[:, 3] * t
    t = t - (slope - jax.lax.stop_gradient(slope)) / jnp.where(used & (curv != 0), curv, jnp.inf)      # implicit derivative of the root
    x = jnp.where(used, (k // 3 + t) * h, n * h)
    return jnp.append(0.0, x), jnp.append(x, n * h), low


def _wells(cs, pcs, pieces, h, b, iota, dG, ip, nstart, ramp, nwell, nquad, sign, scale):
    """Per-well ``(window weight, v tau, N, D, midpoint)`` of one line at pitch ``b``; ``N, D`` are
    ``d_alpha J`` and ``d_s J`` over ``|Ghat|`` and ``tan(pi gamma*/2) = N / |D|``."""
    cB, cT, cS = cs
    n = cB.shape[0]
    iv, t0, t1, v0 = pcs
    m = iv.shape[0]
    pos = jnp.concatenate([v0, _peval(cB[-1], 1.0)[None]]) >= b
    down = pos[:-1] & ~pos[1:] & (iv < nstart)
    up = ~pos[:-1] & pos[1:]
    d = jnp.nonzero(down, size=nwell, fill_value=m)[0]
    ups = jnp.nonzero(up, size=m // 2 + 1, fill_value=m)[0]
    u = ups[jnp.minimum(jnp.searchsorted(ups, d), m // 2)]
    valid = (d < m) & (u < m)
    d, u = jnp.minimum(d, m - 1), jnp.minimum(u, m - 1)
    r1 = (iv[d] + _root_v(cB[iv[d]], b, t0[d], t1[d])) * h
    r2 = (iv[u] + _root_v(cB[iv[u]], b, t0[u], t1[u])) * h
    x, w = _gl(nquad, -1.0, 1.0)
    ang = 0.5 * jnp.pi * x
    # |B| has no maximum inside a piece, so each piece lies in at most one well.  The sine-mapped Gauss rule on every
    # piece resolves the square root at a bounce point and the narrow peak of 1/sqrt(1 - B/b) at a hump of |B| just
    # below the level.
    mid = jnp.where(valid, 0.5 * (r1 + r2), 0.0)
    start = jnp.where(valid, r1, n * h)
    k = jnp.maximum(jnp.searchsorted(start, pieces[1]) - 1, 0)            # the last well that starts before the piece ends
    left, right = jnp.maximum(pieces[0], start[k]), jnp.minimum(pieces[1], r2[k])
    half = 0.5 * jnp.maximum(right - left, 0.0)[:, None]
    phi = 0.5 * (left + right)[:, None] + half * jnp.sin(ang)
    wq = half * 0.5 * jnp.pi * jnp.cos(ang) * w
    idx = jnp.clip(jnp.floor(phi / h).astype(int), 0, n - 1)
    t = phi / h - idx
    Bq, Tq, Sq = _peval(cB[idx], t), _peval(cT[idx], t), _peval(cS[idx], t)
    x2 = 1 - Bq / b
    live = x2 > 0
    rad = jnp.where(live, jnp.sqrt(jnp.where(live, x2, 1.0)), 0.0)
    inv = jnp.where(live, 1.0 / jnp.where(live, rad, 1.0), 0.0)
    wd = (1 - 0.5 * Bq / b) * inv
    well = lambda f: jax.ops.segment_sum((wq * f).sum(-1), k, nwell, indices_are_sorted=True)
    vt = 2 * well(inv / Bq)
    Nn = -well(wd * Tq / Bq**2)                                    # d_alpha J / Ghat
    Dn = well(dG * rad / Bq - wd * (Sq + ip * (phi - mid[k, None]) * Tq) / Bq**2)
    ok = valid & (vt > 1e-30)
    Nn, Dn = jnp.where(ok, Nn, 1.0), jnp.where(ok, Dn, 1.0)
    Nn = sign * scale * Nn                                         # d_alpha J / |Ghat|, sign = sign(Ghat)
    win = (_smooth_step(r1 / ramp) * _smooth_step((nstart * h - r1) / ramp)
           * _smooth_step((n * h - r2) / (0.5 * (n - nstart) * h)))
    return (jnp.where(ok, win, 0.0), jnp.where(ok, vt, 0.0), jnp.where(ok, Nn, 0.0),
            jnp.where(ok, Dn, 0.0), mid), down.sum() > nwell


def _step(g, width):
    u = jnp.clip((g - _GAMMA_TH) / (2 * width) + 0.5, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _event_rate(bud):
    """Hazard of one sampled event: the exposure of an orbit is a mean over lines and transits, not a sum."""
    return bud.hazard * 64 / (bud.n_lines * bud.n_transits)


def _first_event(mo, mi, rate):
    """Competing hazards along the periodic alpha grid.  ``mo``, ``mi`` (bin, level) are the outward and inward event
    mass; crossing a bin of mass ``m`` survives with ``exp(-rate m)``.  Returns the probability that the first event met
    going up (down) in alpha is outward, and the probability that an inward event exists anywhere."""
    n = mo.shape[0]
    tot = rate * (mo + mi)
    first = rate * mo * jnp.where(tot > 1e-8, -jnp.expm1(-tot) / jnp.where(tot > 1e-8, tot, 1.0), 1.0 - 0.5 * tot)
    ar = jnp.arange(n)

    def sweep(sg):          # bin by bin: an (n, n, level) array of all start and end bins is too large
        def step(c, j):
            k = (ar + sg * j) % n
            return (c[0] + tot[k], c[1] + first[k] * jnp.exp(-c[0])), None
        return jax.lax.scan(jax.checkpoint(step), (jnp.zeros_like(tot),) * 2, ar)[0][1]

    return sweep(1), sweep(-1), 1.0 - jnp.exp(-rate * mi.sum(0))


def _fit_derivative(s, f, rows=5):
    """Derivative at ``s[2]`` of the polynomial through the ``rows`` (3 or 5) central rows of ``f`` (rows first)."""
    k = (5 - rows) // 2
    s, f = s[k:5 - k], f[k:5 - k]
    x = s - s[rows // 2]
    inv = jnp.linalg.inv(x[:, None] ** jnp.arange(rows)[None, :])
    return jnp.tensordot(inv[1], f, axes=(0, 0))


def _surface(amp, damp, xm, xn, iota, diota, Ghat, dGhat, nfp, bud, srow, ramp=0.25):
    nturn, nper, nquad = bud.n_transits, bud.nodes_per_period, bud.n_well
    n = nfp * (nturn + bud.n_extension) * nper
    nstart = nfp * nturn * nper
    L, h = 2 * jnp.pi * nturn, 2 * jnp.pi * (nturn + bud.n_extension) / n
    nwell = bud.max_wells or 2 * nfp * nturn + 4
    ncrit = min(bud.max_critical or _critical_slots(nfp, bud), 3 * n)     # a cell has at most 3 candidates
    th = jnp.arange(bud.n_surface) * 2 * jnp.pi / bud.n_surface
    TH, PH = jnp.meshgrid(th, th / nfp, indexing="ij")
    Bg = _series(amp, xm, xn, TH, PH)[0]
    inv_b2 = (1.0 / Bg**2).mean()
    norm = inv_b2 * L * (1 - ramp)
    sign, dG = jnp.sign(Ghat), dGhat / Ghat
    scale = 1 / (2 * jnp.sqrt(srow)) if bud.rho_units else 1.0   # ratio in (rho, alpha)
    phi = jnp.arange(n + 1) * h
    pitch, _ = _gl(bud.n_pitch)
    sg = pitch * pitch * (3 - 2 * pitch)
    unif = (jnp.arange(1, bud.n_panel + 1) / (bud.n_panel + 1))

    def line_data(alpha):
        Bn, Bt, Bp, Btt, Btp, _ = _series(amp, xm, xn, alpha + iota * phi, phi, order=2)
        Sn, St, Sp = _series(damp, xm, xn, alpha + iota * phi, phi)
        cB = _cubic(Bn, Bp + iota * Bt, h)
        cT = _cubic(Bt, Btp + iota * Btt, h)
        cS = _cubic(Sn, Sp + iota * St, h)
        ta, tb = _stationary(cB)
        brk = jnp.stack([jnp.zeros(n), ta, tb, jnp.ones(n)], -1)
        iv = jnp.repeat(jnp.arange(n), 3)
        t0, t1 = brk[:, :3].ravel(), brk[:, 1:].ravel()
        return (cB, cT, cS), (iv, t0, t1, _peval(cB[iv], t0)), Bn, ta, tb, _cuts(cB, ta, tb, h, ncrit)

    def levels(cB, Bn, ta, tb, uniform=True):
        t = jax.lax.stop_gradient(jnp.stack([jnp.zeros(n), ta, tb], -1))
        found = _extrema(cB, ta, tb)
        cand = jnp.where(found, _peval(cB[:, None], t), jnp.nan).ravel()
        count, top = jnp.stack([found.sum(), (found & _peak(cB, t)).sum()]), jnp.fmax(Bn.max(), jnp.nanmax(cand))      # a maximum between nodes can exceed Bn.max()
        cs = jnp.sort(jnp.where(jnp.isnan(cand), top, cand))
        gap = jnp.diff(cs, prepend=-jnp.inf)                    # of more than ncrit levels those closest to the one below go
        pick = jnp.sort(jax.lax.top_k(jax.lax.stop_gradient(gap), ncrit)[1])
        low = jnp.minimum(Bn.min(), cs[0])
        crit = jnp.concatenate([cs[pick], Bn[:1], Bn[-1:], top[None]]
                               + ([low + (top - low) * unif] if uniform else []))
        return jnp.sort(crit), 1e-9 * (top - low), count

    def panels(edges, width):
        """Ends of the panels between sorted ``edges`` and which are wider than ``width``, those first."""
        live = jnp.diff(edges) > width
        order = jnp.argsort(~live)
        return edges[:-1][order], edges[1:][order], live[order]

    # Lagrange map from the panel nodes to a dense Gauss rule: the well integrals are evaluated on the
    # panel nodes, and gamma_c^2 = (2/pi atan(N/|D|))^2, which has narrow resonances where the poloidal
    # drift D vanishes, on the dense rule
    tq = pitch
    td, wd = _gl(bud.n_dense)
    P = np.ones((bud.n_dense, bud.n_pitch))
    for q in range(bud.n_pitch):
        for j in range(bud.n_pitch):
            if j != q:
                P[:, q] *= (td - tq[j]) / (tq[q] - tq[j])
    P = jnp.asarray(P)
    sd, dsd = td * td * (3 - 2 * td), 6 * td * (1 - td)      # the map of the panel nodes

    share = [-(-(ncrit + 1) * j // 4) for j in (1, 2, 3, 4)]

    def wells(cs, pcs, cuts, b, live):
        """The wells of one line at the pitches ``b`` of the panels ``live``.  Unused slots cost little time: a batch without
        a live pitch is skipped, and each batch takes the smallest quarter of the slots that holds its pieces below ``b``.
        The batches are checkpointed: reverse mode keeps only their pitch values, not the (pitch, piece, node) arrays."""
        size = min(bud.pitch_batch, b.size)
        pad = -b.size % size
        x = jnp.pad(b, (0, pad), mode="edge").reshape(-1, size), jnp.pad(live, (0, pad)).reshape(-1, size)
        far = n * h

        def run(pieces, m):
            return lambda b: jax.vmap(lambda b: _wells(cs, pcs, [a[:m] for a in pieces], h, b, iota, dG, diota, nstart,
                                                       ramp * L, nwell, nquad, sign, scale))(b)

        @jax.checkpoint
        def batch(x):
            b, live = x
            left, right, low = cuts
            here = (low < b.max()) & (right > left)
            order = jnp.argsort(~here)
            pieces = [jnp.where(here[order], a[order], far) for a in (left, right)]
            skip = lambda b: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(run(pieces, 1), b))
            tier = jnp.where(live.any(), 1 + jnp.searchsorted(jnp.asarray(share), here.sum()), 0)
            return jax.lax.switch(tier, [skip] + [run(pieces, m) for m in share], b)

        out = jax.lax.map(batch, x)
        return jax.tree.map(lambda a: a.reshape(-1, *a.shape[2:])[:b.size], out)

    def gamma_c_line(alpha):
        cs, pcs, Bn, ta, tb, cuts = line_data(alpha)
        edges, width, count = levels(cs[0], Bn, ta, tb)
        lo, hi, live = panels(edges, width)
        bq = jnp.where(live[:, None], lo[:, None] + (hi - lo)[:, None] * sg, jax.lax.stop_gradient(0.5 * (edges[0] + edges[-1])))
        (win, vt, Nn, Dn, _), over = wells(cs, pcs, cuts, bq.ravel(), jnp.repeat(live, bud.n_pitch))
        npanel = lo.shape[0]
        sh = lambda a: a.reshape(npanel, bud.n_pitch, nwell)
        okp = jnp.all(sh(vt) > 0, axis=1)                          # well present at every node of the panel
        dense = lambda a: jnp.einsum("mq,pqw->pmw", P, sh(a)) * okp[:, None, :]
        wv, Nd, Dd = dense(win * vt), dense(Nn), dense(Dn)
        gam = (2 / jnp.pi) * jnp.arctan2(jnp.where(okp[:, None, :], Nd, 1.0), jnp.where(okp[:, None, :], jnp.abs(Dd), 1.0))
        bd = lo[:, None] + (hi - lo)[:, None] * sd                   # (panel, dense)
        wpd = jnp.where(live, hi - lo, 0.0)[:, None] * dsd * wd / bd**2
        return jnp.sum(wpd * (wv * gam**2).sum(-1)), over.any(), count

    alpha = (jnp.arange(bud.n_lines) + 0.5) * 2 * jnp.pi / bud.n_lines
    S, over_c, count = jax.lax.map(gamma_c_line, alpha)
    jax.debug.callback(_warn_slots, *count.max(0), ncrit)
    gamma_c = jnp.pi / (8 * jnp.sqrt(2.0)) * S.mean() / norm

    # Gamma_alpha: the panels are bounded by the critical levels of every line (so the well topology of all
    # lines is constant on each panel and the b integrand is smooth) and a global uniform grid
    nb, nl, nA, nd = bud.n_bin, bud.n_level, bud.n_pitch_alpha, bud.n_dense_alpha
    td_a, wd_a = _gl(nd)
    sd_a, dsd_a = td_a * td_a * (3 - 2 * td_a), 6 * td_a * (1 - td_a)
    xa = _gl(nA)[0]
    sa = xa * xa * (3 - 2 * xa)
    PA = np.ones((nd, nA))
    for q in range(nA):
        for j in range(nA):
            if j != q:
                PA[:, q] *= (td_a - xa[j]) / (xa[q] - xa[j])
    PA = jnp.asarray(PA)

    def alpha_data(a):
        cs, pcs, Bn, ta, tb, cuts = line_data(a)
        return cs, pcs, cuts, levels(cs[0], Bn, ta, tb, False)[0]

    *data, crit = jax.lax.map(alpha_data, alpha)
    bmin, bmax = Bg.min(), Bg.max()
    grid = jnp.sort(jnp.concatenate([crit.ravel(), bmin + (bmax - bmin) * jnp.arange(nl + 1) / nl]))
    lo, hi, live = panels(grid, 1e-9 * (bmax - bmin))
    size = min(max(1, bud.pitch_batch // nA), live.size)          # panels of one group of pitch_batch pitches
    pad = -live.size % size
    lo, hi, live = (jnp.pad(a, (0, pad), mode=m)[:, None] for a, m in ((lo, "edge"), (hi, "edge"), (live, "constant")))
    bl = jnp.where(live, lo + (hi - lo) * sa, lo).ravel()

    def alpha_line(x):
        cs, pcs, cuts = x
        out, over = wells(cs, pcs, cuts, bl, jnp.repeat(live, nA))
        return [v.reshape(-1, size, nA, nwell) for v in out], over.any()

    nodal, over_a = jax.lax.map(alpha_line, data)                 # wells at the panel nodes, (line, group, panel, node, well)

    def events(line):
        """Per line: ``gamma*``, the precession direction and the cubic B-spline (C2) bins and weights of each
        well on the periodic alpha grid."""
        wv, Nn, Dn, lab, wn = line
        on = wv > 0
        gam = jnp.where(on, (2 / jnp.pi) * jnp.arctan2(jnp.where(on, Nn, 1.0), jnp.abs(jnp.where(on, Dn, 1.0))), 0.0)
        # smooth sign of the precession: a hard sign would drop the jump at D = 0 from the gradient
        direction = jnp.where(on, -sign * Dn / jnp.sqrt(jnp.where(on, Dn**2 + Nn**2, 1.0)), 0.0)
        u = jnp.mod(lab / (2 * jnp.pi) * nb, nb)
        i0 = jnp.floor(u).astype(int)
        t = u - i0
        cub = (1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6
        return gam, direction, [(i0 + j - 1) % nb for j in range(4)], cub, jnp.where(on, wn, 0.0)

    def alpha_panels(x):
        """The integrals over a group of panels.  The levels are independent, so a group needs all lines but no other group."""
        lo, hi, live, nodal = x
        nlev = size * nd
        bd = lo + (hi - lo) * sd_a                               # (panel, dense) pitch values
        wl = (jnp.where(live, hi - lo, 0.0) * dsd_a * wd_a / bd**2).ravel()
        lv = jnp.broadcast_to(jnp.arange(nlev)[:, None], (nlev, nwell))

        def dense(x):
            # the dense pitch rule: gamma_c* has narrow resonances where D = 0
            a, (win, vt, Nn, Dn, mid) = x
            okp = jnp.all(vt > 0, axis=1)
            dn = lambda x: (jnp.einsum("mq,pqw->pmw", PA, x) * okp[:, None, :]).reshape(nlev, nwell)
            return dn(win * vt), dn(Nn), dn(Dn), a + iota * dn(mid), dn(win)

        lines = jax.lax.map(dense, (alpha, nodal))                # (line, level, well)

        def deposit(line):
            gam, _, ij, cub, present = events(line)
            binned = lambda v: sum(jnp.zeros((nlev, nb)).at[lv, i].add(v * c) for i, c in zip(ij, cub))
            return binned(present * _step(gam, bud.threshold_width)), binned(present * _step(-gam, bud.threshold_width))

        mo, mi = (m.sum(0) for m in jax.lax.map(deposit, lines))
        fw, bw, anyin = _first_event(mo.T, mi.T, _event_rate(bud))

        def lost(line):
            _, direction, ij, cub, _ = events(line)
            plus = 0.5 * (1.0 + direction)
            per_well = (plus * sum(fw[i, lv] * c for i, c in zip(ij, cub))
                        + (1.0 - plus) * sum(bw[i, lv] * c for i, c in zip(ij, cub))) * anyin[lv]
            return jnp.sum(line[0] * per_well, -1)

        return jnp.sum(wl * jax.lax.map(lost, lines).sum(0)), jnp.sum(wl * lines[0].sum((0, 2)))

    # checkpointed: reverse mode does not store the (line, level, well) arrays of all groups together
    groups = *(a.reshape(-1, size, 1) for a in (lo, hi, live)), [jnp.moveaxis(v, 1, 0) for v in nodal]
    none = lambda x: (jnp.zeros(()), jnp.zeros(()))
    lost, seen = jax.lax.map(jax.checkpoint(lambda x: jax.lax.cond(x[2].any(), alpha_panels, none, x)), groups)
    scale_a = 0.25 / (bud.n_lines * norm)
    gamma_alpha, f_trapped = scale_a * lost.sum(), scale_a * seen.sum()
    bad = over_c.any() | over_a.any()
    return tuple(jnp.where(bad, jnp.nan, v) for v in (gamma_c, gamma_alpha, f_trapped))


def fast_ion_proxies(booz: BoozerData, budget: FastIonBudget | None = None):
    r"""``(Gamma_c, Gamma_alpha, f_trapped)`` on the interior rows ``2 .. n-3`` of ``booz`` (traceable).

    ``booz`` holds consecutive surfaces; each target row uses itself and its two neighbours on each side
    for the radial derivatives.  ``ixm`` and ``ixn`` must be concrete.  On concrete data an unset ``max_wells``
    or ``max_critical`` is raised to the field (:func:`~neo_jax.ripple.size_budget`); under a trace a row with more
    wells than its slots returns NaN and one with more extrema warns.  See the module docstring for the definitions.
    """
    bud = size_budget(booz, budget or FastIonBudget())
    bmnc = jnp.asarray(booz.bmnc)
    bmns = 0 * bmnc if booz.bmns is None else jnp.asarray(booz.bmns)
    amp = bmnc - 1j * bmns
    s = jnp.asarray(booz.es)
    iota = jnp.asarray(booz.iota)
    Ghat = jnp.asarray(booz.curr_pol) + iota * jnp.asarray(booz.curr_tor)
    xm, xn = np.asarray(booz.ixm, float), np.asarray(booz.ixn, float)
    nfp, nrow = int(booz.nfp), bmnc.shape[0]
    out = []
    for r in range(2, nrow - 2):
        sl = slice(r - 2, r + 3)
        out.append(_surface(amp[r], _fit_derivative(s[sl], amp[sl], bud.n_fit), xm, xn, iota[r], _fit_derivative(s[sl], iota[sl], bud.n_fit),
                            Ghat[r], _fit_derivative(s[sl], Ghat[sl], bud.n_fit), nfp, bud, s[r]))
    return tuple(jnp.stack(v) for v in zip(*out))
