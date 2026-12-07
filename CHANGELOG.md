# Changelog

## Unreleased

- Missing or unusable inputs name what is missing and how to supply it: the CLI prints one line (the control
  files and `boozmn` paths it looked for, `--control`/`--boozmn`) and exits with status 1, `--verbose` keeps the
  traceback; a binary control file raises `ValueError`; the VMEX pipeline without VMEX raises `ImportError` with
  the install command.
- The `pipeline` extra installs VMEX on Python 3.10 too (VMEX 0.13 and later support it); CI runs the VMEX
  pipeline tests on Python 3.10–3.12.

## v1.3.2 - 2026-12-06

- `effective_ripple_3_2` gives the same value for either sign of `G + iota I`. A field stored with
  `G + iota I < 0` (B -> -B, a reversed toroidal angle, or W7-X as written by `booz_xform`) returned -0.0: every
  well was dropped. Values for `G + iota I > 0` are unchanged (#43).

## v1.3.1 - 2026-12-05

- Bound the reverse-mode memory of `fast_ion_proxies`: each pitch batch is checkpointed, the `Gamma_alpha` event
  deposit runs one field line at a time, and the first-event sum accumulates bin by bin. At the default budget on
  one surface the gradient of `Gamma_alpha` through an equilibrium solve peaks at 4.9 GB on a CPU (29.5 GB
  before) and 3.2 GB on an A100 (25.8 GB before); values are equal to round-off and gradients to 1e-10 (#40).

## v1.3.0 - 2026-12-03

- Size the well slots of `fast_ion_proxies` and `effective_ripple_3_2` to the field: on concrete data, and under
  `grad`/`jvp` outside `jit`, an unset `max_wells` is raised to the most wells that start on a line at one pitch
  (`neo_jax.size_budget`); an explicit value below that count raises `ValueError`. Under `jit` an overflowing line
  returns NaN. Values are unchanged where the default slots are enough (#38).
- Evaluate the fast-ion well integrals in batches of pitch values (`FastIonBudget.pitch_batch`), which bounds the
  memory of the well arrays; values and derivatives do not depend on the batch size (#37).
- Reverse-mode derivatives of the effective ripple through `run_neo` with bounded memory
  (`NeoConfig.reverse_mode`) (#24).
- Expose surface scheduling in `NeoConfig.sequential` (#15).
- Fit and evaluate the surface splines with SOLVAX; `solvax>=0.37.0` is a core dependency (#35).

## v1.2.0 - 2026-11-24

- Add `neo_jax.effective_ripple_3_2` and `RippleBudget`: Nemov's effective ripple as bounce integrals along
  Boozer field lines with exact bounce points. The value is continuous in the equilibrium and differentiable in
  forward and reverse mode, with no `while_loop`. It agrees with the field-line integrator, Fortran `xneo` and DESC
  to 0.1 to 3% on the validation set (`docs/validation.rst`). The integrator of `run_neo` is unchanged and stays the
  reference.
- Add `neo_jax.fast_ion_proxies` and `FastIonBudget`: the fast-ion proxies Gamma_c (Nemov et al. 2008) and
  Gamma_alpha (Velasco et al. 2021) from the Boozer spectrum of `|B|`, built on the same bounce integrals and
  differentiable in forward and reverse mode. Gamma_alpha is a smoothed form of the published definition
  (`docs/validation.rst`).

## v1.1.1 - 2026-10-23

- Keep rational-correction periods positive for negative iota while preserving
  signed field-line winding (#17).
- Correct NFP scaling in the rational-surface work guard (#21).
- Handle exact rational closure and reject invalid or overflowing correction
  counts before integer conversion (#22).

## v1.1.0 - 2026-10-18

- booz_xform_jax>=0.5.0 is now a core dependency. boozmn files are read with
  its shared reader, so NEO_JAX and VMEX parse them identically (#19).
- Effective ripple is unchanged: on three decks (including a LASYM-padded
  one) results are bit-identical to 1.0.6, with no slowdown.

## v1.0.6 - 2026-10-15

- Keep cosine and sine Boozer spectra through the readers, the booz_xform_jax
  adapter and the VMEX pipeline, so non-stellarator-symmetric (LASYM) equilibria
  give an effective ripple. Incomplete sine families are rejected (#7).
- One asymmetric case matches STELLOPT NEO to 1.3e-10 relative error; zero sine
  tables reproduce the symmetric path exactly. See docs/validation.rst.

## v1.0.5 - 2026-10-02

- Faster CPU effective-ripple kernels with per-surface stopping.
- Documented cold and warm timings for a callback-free QA profile.

## v1.0.4 - 2026-10-02

- Reduce cold spline compilation and host mapping setup without changing
  integration controls.
- Align packed spectra with radial iota and current profiles; reject ambiguous
  metadata.
- Require booz_xform_jax 0.4.3 for the VMEX pipeline.

## v1.0.3 - 2026-10-01

- Reuse compiled surface kernels across surfaces and coefficient updates.
- Use the maintained VMEX pipeline with booz_xform_jax 0.4.2 or newer.
- Keep axisymmetric extrema finite and reject unsupported asymmetric NetCDF geometry.
- Refresh Fortran accuracy comparisons, timings, examples and capability documentation.

## v1.0.2 - 2026-05-25

Slim-package and fixture-distribution update.

Highlights

- Removed the large NCSX Boozer NetCDF and the uncompressed legacy
  ``current.dat`` reference from the repository history.
- Added an external-fixture resolver so opt-in NCSX examples and regression
  tests fetch the large Boozer file from a GitHub release asset cache instead
  of bundling it into normal clones or package artifacts.
- Kept GitHub Actions coverage for the NCSX path by enabling explicit fixture
  fetches in CI, while retaining slim default behavior for local checkouts.
- Guarded the PyPI release workflow so auxiliary fixture-only releases do not
  fail packaging automation.
- Reduced the source and wheel distributions to roughly 64 KB with no large
  test fixtures included.

## v1.0.1 - 2026-04-18

Packaging and release-preparation update.

Highlights

- Removed version pins from runtime, development, and documentation dependencies.
- Expanded GitHub Actions CI to Python 3.10, 3.11, and 3.12.
- Reworked CLI parity tests to use committed ``xneo`` reference fixtures, so
  parity is checked without needing a local STELLOPT build.
- Added installed-package CLI smoke coverage in CI.
- Added a docs build job to GitHub Actions.
- Added a trusted-publishing workflow for PyPI releases.
- Documented direct PyPI installation with ``pip install neo-jax``.

## v1.0.0 - 2026-04-17

NEO_JAX 1.0.0 is the first full GitHub release of the code as a standalone
solver for effective ripple and related trapped-particle diagnostics in Boozer
coordinates.

Highlights

- Standalone Python and JAX solver for `epsilon_effective` and related
  diagnostics.
- Clean high-level API built around `NeoConfig`, `run_neo`, `NeoResults`, and
  direct support for in-memory Boozer objects.
- End-to-end VMEC→Boozer→NEO pipeline helpers through `vmec_jax` and
  `booz_xform_jax`.
- JAX scan backend, streamed/vectorized Fourier modes, GPU smoke coverage, and
  reusable compiled pipeline entrypoints.
- File-based CLI workflow with `xneo`, `xneo_jax`, and `python -m neo_jax`.
- Low-`|iota|` preflight safeguards plus an opt-in approximate fallback for
  pathological rational-surface workloads.
- Expanded scientific documentation covering theory, numerics, geometry
  loading, runtime controls, testing, and source structure.
- Hardened CI so optional VMEC example-data dependencies skip cleanly when they
  are not present in the GitHub Actions environment.

Release status

- Current release tag: `v1.0.0`
- Package version: `1.0.0`
- Default branch: `main`
- GitHub Actions CI: passing on the release commit
