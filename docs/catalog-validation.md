# Catalog preset validation

The built-in examples are initial-value or boundary-value demonstrations, not
guarantees of bounded solutions for every parameter choice. For a chaotic
system, successful finite integration over the displayed interval does not
prove long-time boundedness or a Lyapunov exponent. The sampled-derivative
residual can be large on rapidly varying trajectories without establishing
that the adaptive integrator failed.

## Revised presets

The default scalar 2D PDE grid is now 100 × 100, matching the vector 2D PDE
default. The scalar 3D default remains 25 points per axis. The user can increase
resolution manually (subject to the existing per-axis maximum and resource
warnings). For the 12 built-in scalar 2D cases, in a Linux Python 3.12.16 source
run, comparing the default grid to the coincident nodes of a 199 × 199 grid
yielded maximum relative-to-peak differences below 0.000252. Laplace's
analytical solution was reproduced to about 2.3e-14 maximum absolute error;
the sinusoidal Poisson solution to about 4.3e-6. These are sample-specific
observations, not a universal error guarantee. Typical 100 × 100 pipeline
times on that host were 0.20–0.28 s, excluding interpreter startup.

The following named models were corrected or given documented initial data.
Existing internal catalog keys/function names are preserved, but previously
exported parameter values for corrected models are **not numerically
interchangeable** with the revised definitions.

| Catalog key | Change and variant |
| --- | --- |
| `arneodo` | Cubic restoring term and positive linear damping; a=-5.5, b=3.5, c=1; reference initial state (0.2, 0.2, -0.75). Here c multiplies z rather than x³. |
| `bouali_attractor` | Six-parameter formulation with a=4, b=1, c=1.5, s=1, alpha=0.3, beta=0.05. Old a=0.3 is now alpha; the model vector field is different. |
| `four_wing` | Reduced three-parameter four-wing formulation, a=0.2, b=0.01, c=-0.4. The coefficients now follow the stated equations; previous parameter values cannot be reused as equivalents. |
| `genesi_attractor` | Renamed in the UI to Genesio–Tesi; verified jerk formulation with a=1.2, b=2.92, c=6, initial state (0.2, -0.3, 1). The old Rössler-like implementation was not this model. |
| `rossler_hyperchaos` | Vector field and parameters unchanged; use the documented reference initial state (-10, -6, 0, 10). |
| `stationary_schrodinger_ho` | Use E=1 and analytical ground-state initial data at x=-3. The displayed equation uses scaled energy E=2 times the physical energy in oscillator units; the wave shape has unit peak, not unit probability normalization. |

### References

- Arneodo-Coullet-Tresser formulation: [MathWorld](https://mathworld.wolfram.com/Arneodo-Coullet-TresserSystem.html); [Brown University chaos tutorial](https://www.cfm.brown.edu/people/dobrush/am34/Matlab/ch3/chaos.html) for the corresponding initial state (using a sign/parameter convention stated there).
- Bouali and reduced four-wing variant: [Nature Communications, 10.1038/s41467-025-63019-8, Table II](https://www.nature.com/articles/s41467-025-63019-8); the selected three-parameter four-wing form is that table's convention.
- Genesio–Tesi: [Chaos, Solitons & Fractals, parametric convergence and control](https://www.sciencedirect.com/science/article/abs/pii/S0960077907007679); [Brown University chaos tutorial](https://www.cfm.brown.edu/people/dobrush/am34/Matlab/ch3/chaos.html) for initial state and equivalent parameter convention.
- Rössler hyperchaos: [Scholarpedia, Hyperchaos](https://www.scholarpedia.org/article/Hyperchaos).

## Regression checks

Run the catalog-focused tests from the project root after installing the
development environment:

```bash
pytest tests/test_default_quality.py tests/test_parameters_dialog_inputs.py
```

These check analytical PDE/ODE cases, vector fields at nonzero states and
bounded completion of the revised default intervals. They do not prove all
possible solutions or guarantee results for arbitrary inputs.

## Whole-catalog audit (125 presets)

All 48 scalar ODEs, 50 vector ODEs, 10 difference equations, 12 scalar 2D PDEs,
4 scalar 3D PDEs and the vector 2D PDE were inspected at their catalog defaults.
The audit checked the displayed definitions, implementations, parameter usage,
finite initial data and complete pipeline execution in isolated processes, with
an 18 s limit per case including interpreter startup, using Python 3.12.16 on
Linux. All 125 completed and returned finite results after the first corrections.
This is a numerical smoke test rather than proof of every model's provenance,
accuracy or stability over arbitrary domains. In particular, a validated
default does not validate custom inputs crossing singular points.

The second review found the following independently demonstrable discrepancies.
The historical keys and callable names remain unchanged.

| Key | Action |
| --- | --- |
| `sprott_s` | Rename to Sprott B: the actual field matches Case B in the author's catalog. |
| `nose_hoover` | Correct the unit oscillator to q'=p, p'=-q-ζp, ζ'=p²-1; no general claim of chaos or ergodicity. |
| `qi_chaos` | Correct the sign of the linear second-coordinate term (−y), choose the published a=35, b=8/3, c=80 regime. The old field and parameters are not interchangeable. |
| `t_system` | Keep the field; use Tigan's example a=2.1, b=0.6, c=30 and (0.1, −0.3, 0.2). |
| `holling_tanner` | Preserve the field under its correct Rosenzweig–MacArthur (Holling II) name. |
| `wang_sun_chaos` | Preserve the polynomial system, describe it as a quadratic Lorenz-type system, not the published Wang–Sun attractor. Do not promise chaotic dynamics. |
| `dee_attractor` | Preserve the coupled oscillator. Since (z−ax)'=bx², a bounded recurrent attractor with nonconstant x and b>0 is not justified; do not identify it as a named chaotic attractor. |
| `oregonator` | Describe the actual two-variable quasi-steady Oregonator reduction and the passive tracking variable; not the original three-concentration model. |
| `wilson_cowan` | Describe the implemented simplified input/potential-based rate model, not the original population activity-fraction formulation. |
| `selkov_glycolysis` | Correct the two-parameter reduced form (a+x²)y−x, b−(a+x²)y. Previously b was ignored; old a and b do not have equivalent meanings. |
| `goodwin_oscillator` | Use k as maximum production rate in the negative-feedback term; previously k was ignored. The default k=1 is unchanged. |
| `airy_equation`, `hermite_ode`, `laguerre_ode`, `bessel_ode`, `legendre_ode`, `kummer_ode`, `emden_fowler` | Exact or high-precision initial data for recognizable reference solutions; no vector field change. Correct Bessel description from spherical to cylindrical. |
| `stationary_schrodinger_well` | Use the even bound ground-state shape for V0=10, a=1; E≈1.4072147247701607 solves k tan(ka)=sqrt(V0−E), where k=sqrt(E). Peak=1, not probability normalized. |

Analytical test coverage now includes Airy Ai, H₂, L₁, J₀, P₂, M(1,1,x)=exp(x),
the n=5 Lane–Emden solution, even finite square well and harmonic ground state,
conservation of population in closed SIR/SIRS/SEIR, and Rabi probability.
The reduced Oregonator is stiff; consider an implicit integrator for that
example, rather than judging stiffness from RK45 alone. Numerical results for
custom inputs near singularities or from discontinuous RHS still require care.

### Additional sources

- [Sprott's original simple chaotic flows catalog](https://sprott.physics.wisc.edu/simplest.htm).
- [Hoover's thermostat formulation](https://www.williamhoover.info/IIT-8.pdf) and
  [Zeroth Law investigation on the logarithmic thermostat, Eq. 11](https://pmc.ncbi.nlm.nih.gov/articles/PMC6076236/).
- [Qi et al., Analysis of a new chaotic system (2005)](https://www.sciencedirect.com/science/article/abs/pii/S0378437104016127);
  [parameter regime](https://www.nature.com/articles/s41598-025-34605-z).
- [Tigan (2006), Fig. 1](https://www.carpathian.cunbm.utcluj.ro/wp-content/uploads/2006-vol-22/carpathian_2006_22_153_161.pdf).
- [Models in growth and interaction, William & Mary, predator-prey models](https://jxshix.people.wm.edu/2013-taiwan/lecture2-taiwan.pdf)
  (Rosenzweig–MacArthur vs Tanner).
- [Oregonator equations](https://mathworld.wolfram.com/Oregonator.html), with the
  quasi-steady condition on the fast concentration giving the two-variable system.
- [Sel'kov model](https://mathworld.wolfram.com/SelkovModel.html).
- [Goodwin oscillator, Eqs. 4–5](https://pubs.acs.org/doi/10.1021/acssynbio.7b00442).

For catalog entries that were not matched to an independent primary model
reference, the successful smoke test and formula review are the evidence
available; no catalog-wide formal certification of scientific accuracy is
claimed.
