Differentiability
=================

NEO_JAX is designed for end-to-end automatic differentiation when coupled with
JAX-native equilibrium and Boozer transforms. :cite:`vmex,booz-xform-jax,jax-docs`

Key design choices
------------------

The implementation exposes JAX where it matters most:

- Pure JAX array operations for spline evaluation and ODE right-hand-sides.
- A scan-based integrator (``flint_bo_jax``) that keeps the time-stepping loop
  on-device for JIT compilation.
- Static configuration bundles (grid sizes, mode limits) to avoid recompilation.
- A JAX-native surface-scan path for repeated multi-surface execution.

Limitations and roadmap
-----------------------

The JAX backend includes the same main transport logic as the Python solver,
including the rational-surface correction path when applicable. For
differentiable workflows, keep file-output and debugging callbacks disabled,
since they introduce host-side effects.

For performance-critical workflows, we recommend:

- JIT-compiling the scan backend over batches of surfaces.
- Using 64-bit precision when matching Fortran outputs.
- Keeping diagnostic prints off during JIT execution.

Select ``NeoConfig(reverse_mode=True)`` for first-order reverse-mode
(``jax.grad``/``jax.vjp``), together with ``jax_surface_scan=True`` when calling
``run_neo``. The reusable ``build_vmec_boozer_neo_jax`` builder uses the same
configuration option. The default remains the forward-mode implementation
(``jax.jvp``/``jax.jacfwd``); forward JVP and higher-order derivatives of the
reverse-mode implementation are not supported.

Reverse mode preserves the same numerical solution, including the rational
correction. Dynamic rational loops use binary checkpoint replay: storage grows
as the logarithm of the trip count, and reverse replay takes O(N log N) work.
Newton extrema refinement and the base field-line scan rematerialize their
intermediate calculations during the pullback. Field coefficients, geometry,
Boozer currents and rotational transform all remain differentiated.

With a finite ``max_rational_field_periods``, eager solves retain the work-limit
exception. A compiled solve checks the current live iota and returns NaN transport
outputs with ``diagnostics["rational_work_limit_exceeded"]`` set on rejected
surfaces; the expensive integration branch is skipped. Reject nonfinite outputs
before taking an optimization step. A batch-dependent guard rejects outer
``vmap`` execution because batching a conditional can execute both branches;
use ``jax.lax.map`` for serial guarded solves.

For the same reason use ``jax.lax.map`` to evaluate :func:`neo_jax.fast_ion_proxies`
on several fields. The kernel skips empty batches of pitch values and picks the
number of slots per batch. Under ``vmap`` every size runs for every batch.

Mode filtering requires static mode metadata or explicit ``mode_indices`` when
using the low-level converter. Float surface selection requires static flux
metadata; preselect surfaces before JIT or use integer surface indices.

The derivative is local to the selected extrema, particle trapping branches,
and rational-work decisions. Their discrete changes are not smooth; check
finite differences away from these transitions and check sensitivity to the
numerical resolution before optimization.

For a smooth optimization objective use :func:`neo_jax.effective_ripple_3_2`: the same effective ripple
as bounce integrals along Boozer field lines (exact bounce points, smooth window weights, no ``while_loop``),
differentiable in forward and reverse mode, with a :class:`neo_jax.RippleBudget` for its resolution.

What differentiates cleanly
---------------------------

The cleanest differentiated paths are:

- geometry-to-output calculations that stay in the JAX backend
- repeated solves built with :func:`neo_jax.build_vmec_boozer_neo_jax`
- parameter studies using forward-mode sensitivities

Practical guidance:

- use ``jax_surface_scan=True`` when the solve should stay on device
- reuse compiled callables rather than rebuilding geometry in every outer step
- prefer forward-mode when the number of design variables is modest
- disable diagnostic dumps in differentiable runs

JAX-native Boozer transforms
----------------------------

For a fully differentiable pipeline, pair NEO_JAX with the functional API
in ``booz_xform_jax.jax_api``. This avoids Python loops over surfaces and keeps
all arrays on-device for JIT and ``jax.grad``.

For repeated solves, use :func:`neo_jax.build_vmec_boozer_neo_jax` to build a
reusable, optionally JIT-compiled callable that closes over the static Boozer
constants and grid setup.
