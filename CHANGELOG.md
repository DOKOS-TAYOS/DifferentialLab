# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Respect disabled XDG Desktop directories and escape literal installation paths
  when generating Linux launchers, including paths with spaces and percent signs.
- Invoke the installed Linux/macOS entry point with the virtual environment's
  Python directly, avoiding shell expansion of special characters in its path.
- Check installed dependencies in the Linux/macOS project virtual environment
  before reporting setup success, and document launcher and dependency diagnostics.

## [1.1.0] - 2026-12-26

### Security

- Treat Windows source-installer shortcut paths as data, including literal icon paths with special characters.

### Fixed

- Default scalar 2D PDE grids now start at 100 × 100; retain manual refinement.
- Correct Arneodo, Bouali, Four-Wing, Genesio–Tesi, Qi, Nosé–Hoover and Sel'kov
  model definitions and restore the Goodwin production parameter. Use documented
  Rössler hyperchaos and T-system initial data; improve special-function and
  square/harmonic-well presets. Previous coefficients for corrected models are
  not interchangeable.
- Clarify mislabeled or simplified models without changing valid vector fields;
  add catalog validation notes, references and analytical regression tests.
- Preserve the selected N-body dimension when applying curated planar presets;
  pad positions and velocities with zero z components in 3D.

### Changed

- Run standard and advanced calculations in cancellable child processes; cancel
  with the Working dialog button or close control, and clean child resources on
  application close.
- Compact standard and advanced result controls and workflow headers, align button
  geometry, and show up to six visible series per row.
- Increase the default figure height by 10%, improve surface and polar layouts,
  and format mathematical plot labels without an external TeX installation.
- Separate N-body center-of-mass deviation and moment of inertia diagnostics;
  label momentum components without changing the solved data.
- Extend CI to Python 3.14 and 3.15 and Windows 3.14 package smoke checks;
  retain Python 3.12+ and use the actual Python interpreter for type checking.

### Security

- Align the source build and development tool minimums with the reviewed Store adapter minimums; preserve runtime dependencies and Python support.
- Audit source dependencies across maintained Python configurations and clarify
  that third-party and native components retain their applicable license terms.

## [1.0.1] - 2026-09-25

### Changed

- Set the default base UI font size to 13 and made Linux setup, run, and desktop
  launchers use the project virtual environment without requiring shell activation.
- Added an XDG-aware Linux application-menu launcher and an optional Desktop
  launcher when the user's Desktop directory exists.
- Synchronized maintained user, developer, API, and in-app reference documentation with the published 1.0.0 implementation.

## [1.0.0] - 2026-09-22

### Changed

- Added the **Aerodynamics 3D** Advanced Problem: a lightweight incompressible periodic
  Cartesian structured-grid solver with 3D Fourier projection, immersed/penalized sphere,
  ellipsoid, box, and finite-span NACA 0012 wing obstacles, cached visual result views,
  Cd/Cl/Cs histories, and shared volumetric-history performance guardrails.
- Corrected 3D Brinkman penalization, rejected obstacles crossing the periodic box, normalized
  streamline integration, and upgraded 3D flow, streamline, and slice result views to cached,
  stable-scale animations with continuous analytical obstacle surfaces.
- Reordered Advanced Results tabs and display defaults so the most representative visual views appear first, while diagnostics and conservation views remain secondary.
- Polished tooltip input-modality handling, clarified optional ODE event detection, improved narrow-window text wrapping, and refined Standard Results sizing and responsive control layout.
- Modernized Advanced result view controls with responsive grouped layouts, accessible multi-item selectors, immediate readonly-selector updates, and explicit updates for editable FPUT inputs.
- Standardized all nine Advanced result dialogs with a shared result shell, compact factual summaries, screen-aware sizing, and fixed neutral Close footers.
- Standardized all nine Advanced setup dialogs with consistent headers, scientific sections, and fixed neutral/primary action footers.
- Made Advanced setup forms screen-aware and vertically scrollable at narrower or shorter window sizes.
- Added progressive disclosure for existing FPUT study modes, N-body generators, and Schrödinger potential and initial-state settings.
- Redesigned every Custom equation-family editor into a responsive definition/reference workspace.
- Added a shared, keyboard-accessible SymbolPalette with literal insertion into the last active editor.
- Replaced Function Transform's copy-only Unicode reference with direct function/parameter insertion.
- Moved contour-plot scientific-notation offsets away from plot titles to avoid ambiguous overlap in very small-value PDE slices.
- Made Help dialog Close actions neutral so ordinary dismissal no longer uses destructive styling.
- Modernized Result visualization controls with responsive grouped layouts, accessible multi-series selection, physical 3D slice coordinates, and contextual Vector PDE origins.
- Rebuilt standard Results as a screen-aware, resizable workspace with an adjustable summary/visualization split.
- Reorganized Results into factual run summaries, computed metrics, events, and collapsible solver diagnostics.
- Added Results -> Modify setup navigation that restores the retained Configuration state for re-solving.
- Moved CSV and JSON data exports into the fixed Results footer while preserving plot-toolbar figure export.
- Refined the background-task progress dialog with clearer operation/status hierarchy and an indeterminate progress state that cannot be dismissed while non-cancellable work is running.
- Made Configuration forms responsive and family-sized, with structured PDE axis and boundary tables and clearer initial-condition tables.
- Added progressive disclosure for optional ODE events and grouped checkbox controls for computed metrics.
- Added stateful Equation -> Configuration navigation, including Back with retained raw inputs and per-equation configuration snapshots.
- Made the built-in equation browser searchable and resizable with full-height Categories, Equations, and Details panes.
- Made Settings resizable and reorganized its four sections with scannable internal subgroups, a fixed action footer, and screen-aware sizing.
- Added editable color previews with the standard system color chooser to individual color settings.
- Added a confirmed Restore Defaults action that updates the form without saving until Save & Restart is selected.
- Reorganized Settings into user-facing Appearance, Plots, Solver Defaults, and Advanced groups with readable field labels while keeping technical .env keys available as control tooltips.
- Refined the Main Menu hierarchy so core workflows share a clear primary action treatment while Help, Settings, and Exit remain neutral secondary actions.
- Made Function Transform a resizable configuration-and-visualization workspace with an adjustable pane split.
- Changed Function Transform to an explicit Update workflow: input, domain, transform, and display changes wait for the user to press Update.
- Standardized user-facing equation-family names and refreshed Help to match the current 125-equation catalog and Continue workflow.
- Improved tooltips so keyboard focus can reveal help text without replacing existing widget bindings, and increased tooltip text to a readable size relative to the configured UI font.
- Made Help and Transform Help windows resizable, with text wrapping to their visible scroll viewport.
- Made Help section headers keyboard accessible with a clearly visible focus treatment.

### Fixed

- Hide Taylor-only transform controls unless the Taylor series transform is selected.
- Prevented Help text from clipping at the right edge after resizing.

## [0.7.0] - 2026-09-19

### Added

- Added the dedicated **Fermi-Pasta-Ulam-Tsingou Experiment** Advanced Problem with
  fixed-end alpha/beta Hamiltonians, deterministic Velocity Verlet and legacy RK4,
  modal recurrence diagnostics, strain views, and alpha recurrence-scaling studies.

- Added the **Gravitational N-Body Dynamics** Advanced Problem: curated Figure-eight,
  Lagrange, and Pythagorean three-body studies; 2D/3D general systems up to 100 bodies;
  softened Newtonian gravity, diagnostics, visualization notebook, and MP4 orbit export.

- Added MP4 export to every interactive animated result view, including the main
  Schrodinger TD, nonlinear-waves profile, and transient Pipe Flow animations.

- Added `Axis Sweep` result views for stationary scalar 2D and Vector PDE results,
  plus selectable x/y/z plane sweeps for scalar PDE 3D results. Sweeps use spatial
  coordinates rather than physical time and support matching MP4 export.

- Added reusable stationary-PDE axis-sweep preparation and frame-labelled animation
  infrastructure for result views.

- Added coefficient-derived KdV one-soliton and separated-soliton-train controls,
  including the default two-soliton overtaking setup and reproducibility metadata.

- Added compact selectable KdV soliton overlays, peak-tracked where distinguishable and
  smoothly bridged through ambiguous overlaps, plus the diagnostic residual
  `u - Σ(tracked soliton profiles)` to supported soliton profile animations.

- Added four built-in scalar 3D PDE examples: manufactured sine Poisson, localized heat
  source, anisotropic diffusion, and screened Poisson.
- Added catalog boundary defaults for rectangular PDE controls and a nontrivial Laplace
  preset, corrected the simple-pendulum and Allee-effect defaults, and made the built-in
  Vector PDE a manufactured nontrivial problem with a documented exact solution.

### Fixed

- Fix inertial N-body animation COM markers and validate custom coincident states
  using the configured gravitational constant and softening.

- Corrected KdV ETDRK4 coefficients to retain complex full-contour means and cleanly reject
  non-finite numerical evolution instead of returning corrupted results.

## [0.6.0] - 2026-09-19

### Added

- Added time-evolving speed-field, streamline, and centerline-profile animations to
  the 2D aerodynamics results, with matching MP4 export for every animated view.
- Added time-evolving 2D k-space and density-surface animations to the Schrodinger TD
  results, plus NLSE/KdV spectrum animations with matching MP4 export.
- Added selectable 2D field, 3D surface, and 2D FFT power-spectrum animations to the
  nonlinear membrane results dialog, with matching MP4 export for every selected view.

### Fixed

- Restored Antenna Radiation result plots by keeping Matplotlib axis type casts runtime-safe.

### Changed

- Improved Pipe Flow result visualizations with unit-aware pressure, separated geometry
  and steady-flow profiles, spatial steady diagnostics, and scale-separated transient diagnostics.
- Deferred animated spectrum-tab construction until first selection and bounded spectrum
  history FFT temporaries to one stored frame for Schrodinger TD and nonlinear waves.
- Corrected low-amplitude membrane animation scaling and included cached float32
  spectrum history in the membrane memory advisory.
- Made coupled-oscillator animation labels readable for large mode counts and added
  MP4 export that matches the currently selected oscillator or mode view.
- Set the standard Vector PDE interactive grid default to 100 × 100 while keeping
  larger user-selected grids behind the existing performance advisory.
- Kept Tk-backed parameter state out of solver workers and deferred cyclic garbage collection
  until their Tk-thread completion callbacks, preventing 3D PDE solves from leaving the loading
  dialog open after Tk finalizer thread errors.
- Deferred PDE backend imports until a PDE route is selected, reducing the standard ODE cold start.
- Sized and materialized ResultDialog before embedding its initial Matplotlib canvas.
- Synchronized replacement Matplotlib figures with the existing Tk canvas dimensions to prevent stale plot regions.
- Closed Matplotlib figures owned by ResultDialog during animation replacement and dialog shutdown.
- Consolidated release, dependency, logo, and documentation metadata around their canonical sources.
- Vectorized safe custom membrane initial-displacement expressions while retaining scalar callable
  fallback, removed a redundant fixed-boundary acceleration copy, and normalized coupled-oscillator
  mass/coupling specifications once per solve.
- Added conservative direct-coefficient fast paths for structurally explicit scalar 3D and
  vector PDE expressions, and compacted internal scalar 3D boundary workspaces.
- Preserved dense interpolants for public IVP calls while skipping their allocation in the
  sampled application pipeline, where only sampled results and event diagnostics are used.

## [0.5.0] - 2026-09-16

### Added

- Added parameterized Advanced Problems contract smoke coverage for all seven registered
  plugins, including lazy descriptors, callable dialog entry points, and finite
  representative numerical solves.
- Added display-only Cartesian/polar, cylindrical, and spherical coordinate utilities with
  deterministic singular-origin vector bases; scalar 2D polar re-sampling, Vector PDE
  component/magnitude/quiver/stream/radial-tangential views, and shared 3D slice extraction.
- Added structured scalar PDE diagnostics for discrete residual norms, sparse matrix size,
  nonzero count, and a bounded small-system condition estimate.
- Added structured scalar-2D Dirichlet, Neumann, and Robin boundary objects plus
  mathematically wrapped one-axis/two-axis periodic grids with non-duplicated endpoints.
- Added linear strongly elliptic Vector PDE systems in 2D with six matrix-valued
  operator coefficients, full coupled residual-affinity probing, sampled principal-symbol
  validation, explicit shared/component boundary rules, component-major sparse assembly,
  global/per-component diagnostics, and one coupled catalog example.
- Integrated `Vector PDE` into the standard equation, parameter, result, and export flow
  with safe indexed residual notation and component/magnitude field views.
- Added a dedicated scalar linear elliptic PDE 3D solver with affine residual and direct
  coefficient paths, strict 3x3 principal-matrix validation, mixed-derivative sparse
  stencils, six-face Dirichlet/Neumann/Robin data, periodic axes, algebraic diagnostics,
  standard-workflow dispatch, pre-run sparse-memory advice, and orthogonal slice access.
- Added typed IVP options for events, analytic Jacobians, vectorized evaluation, and
  first-step control; structured ODE work/status/event diagnostics; and safe terminal or
  directional event expressions in the standard ODE dialog.
- Added a typed SciPy BVP wrapper plus automatic, forced-shooting, and forced-BVP
  multipoint strategies with deterministic bounded initial meshes and explicit
  incompatible-condition failures.

### Security

- Added Dependabot configuration for Python dependencies and GitHub Actions.
- Documented GitHub CodeQL default setup and added a weekly/manual `pip-audit`
  dependency audit workflow.
- Added a repository security policy for private vulnerability reporting.
- Hardened expression parameter handling so unsafe parameter names are rejected and
  user parameters cannot shadow approved math functions during expression evaluation.
- Restricted the update checker to HTTPS version URLs.

### Changed

- Hardened package distribution contents, clean-install smoke verification, and cross-platform CI;
  CI now enforces at least 70% coverage for the tested runtime core.
- Stabilized Advanced Problems cleanup by cancelling pending Tk animation playback when
  a result view is replaced or its dialog closes.
- Restricted planar Vector PDE views (quiver, stream, and radial/tangential) to
  exactly two components, preserving component and magnitude views for larger systems.
- Corrected cylindrical vector-component transforms so every returned component uses
  the common broadcast shape of its vector and coordinate inputs.
- Preserved zero-valued ODE solver options through explicit `None` resolution, including
  the `max_step=0` infinity sentinel when callers supply their own evaluation grid.
- Corrected automatic multipoint routing so every compatible endpoint-only condition set
  after the all-at-start IVP shortcut uses BVP, including conditions entirely at `x_max`.
- Reject ODE event expressions during parsing unless their test evaluation produces
  exactly one finite real scalar.

- Hardened the scalar 2D PDE solver with strict domain, grid, mask, boundary-data,
  coefficient, affine-residual, ellipticity, sparse-solve, and finiteness validation.
- Corrected nonzero outward-normal Neumann signs on all rectangular edges, made
  mixed-derivative boundary elimination geometry-aware, and rejected spatially
  inconsistent positive/negative ellipticity orientation.
- Split scalar-2D PDE validation, boundary substitution, sparse assembly, and public
  types into focused modules while preserving the `solve_pde_2d()` legacy signature.
- Made corner behavior explicit, removed the zero-valued Neumann reconstruction fallback,
  and validate ellipticity orientation independently in each connected mask component.
- Detect a constant-field numerical nullspace before sparse PDE solves, including large
  periodic Laplacian systems whose zero right-hand side can otherwise hide singularity.

- Expanded CI to run on `main` and `dev` for Python 3.12 and 3.13, with ruff linting,
  ruff format checks, pytest, and pyright.
- Configured pytest to use the repo-local ignored `.pytest-temp` directory for
  temporary files, avoiding Windows temp-permission issues.
- Refreshed repository documentation to match the current 0.4.1 codebase, including
  setup/run modes, solver coverage, complex-problem plugins, configuration defaults,
  logging behavior, API docs, and the pytest/ruff/pyright workflow.
- Aligned `.env.example` with the current `ENV_SCHEMA` defaults, including log
  rotation settings.
- Ignored the local `.tmp/` scratch directory used by sandboxed test runs.
- Improved the logging setup with rotating log files, safer handler reconfiguration, nested log-path support, and graceful console fallback when file logging cannot start.
- Removed the unused internal `_is_uniform` helper from the coupled oscillators model.
- Extracted shared internal complex-problem dialog helpers to reduce UI duplication across simpler solver dialogs.
- Extracted shared internal result-dialog helpers to centralize embedded figure cleanup and animation reset logic.
- Refactored coupled oscillators and standard parameter dialogs to use typed input-collection helpers before solver dispatch.
- Added explicit function annotations across internal source modules.
- Reused a shared background-task helper for solver dialogs and split the standard parameters dialog UI into focused private builders.
- Reduced high-resolution PDE overhead by switching masked-domain classification and sparse assembly to compact integer grids with preallocated buffers.
- Reduced ODE residual/PDE/aerodynamics/pipe-flow overhead by reusing precomputed RHS values, adding a direct PDE coefficient fast path for coordinate-only right-hand sides, avoiding extra periodic derivative temporaries, and stabilizing transient pipe-flow defaults.
- Deferred large Schrödinger and nonlinear-wave `magnitude`/`phase` arrays until first access, and added pre-run performance advisories for expensive solver configurations.
- Hardened expression validation against unsafe attribute access and added opt-in solver controls for lower-memory Schrödinger histories and skipped ODE RHS post-processing.
- Reduced transform import overhead, reused exponential-rate statistics work, and added opt-in lower-memory nonlinear-wave histories.
- Reused result-plot canvases on view changes, debounced resize redraws, and collapsed membrane history summaries into a single energy/extrema pass.
- Added a repo-local `pyright` configuration, tightened Tk/matplotlib typing in shared UI helpers, and cleaned transform/solver typing hotspots until `pyright` reports zero errors.
- Refreshed user-facing dialog copy across the main UI, equation setup, transforms, results, settings, performance warnings, and advanced-problem workflows.

## [0.3.2] - 2026-03-05

### Added

- **Complex Problems** module *(experimental)*: special cases with custom UIs (coupled harmonic oscillators). Still in development; may contain bugs.
- Main menu: new "Complex Problems" button
- Configuration: UI Tooltips (delay, wraplength, padding)
- Configuration: Plot Phase-Space (start/end marker colours and size)
- Configuration: Plot 3D / Contour (colormap, contour levels, alpha, colorbar shrink)
- Loading dialog for long-running solves
