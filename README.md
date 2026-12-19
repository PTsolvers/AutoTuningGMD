# AutoTuningGMD

[![DOI](https://zenodo.org/badge/1091941098.svg)](https://doi.org/10.5281/zenodo.17669385)

This repository archives scripts that allow to reproduce results of the submitted manuscript to Geoscientific Model Development.
Automatic Dynamic Relaxation (DR) and Powell-Hestenes / Dynamic Relaxation (PHDR) solvers using Finite Difference (FD) and Face-Centered Finite Volume (FCFV) discretisations.

The iteration parameters are set automatically with [DynamicRelaxationTools.jl](https://github.com/tduretz/DynamicRelaxationTools.jl):
- diagonal preconditioner and λmax by colour probing and Lanczos iterations;
- λmin estimated during the iterations (Rayleigh quotient), or adaptive-restart DR (AR-DR);
- balanced inner solves and a penalty parameter set from the viscosity field for the Powell-Hestenes loops;
- relaxation of nonlinear coefficients;
- initial guess of each time step by extrapolation of the previous solutions (time-dependent models, `extrap` keyword: 2 = linear, 3 = quadratic, 0 = previous solution).
- stopping tests with `StoppingCriterion`: relative residual, or the first met of the relative and RMS residuals (Moulas et al. 2019, visco-elasto-viscoplastic, inner solves of the compressible inclusion), per field.
- optional FSAI preconditioner (`precond=:fsai`, default `:jacobi`), see below.

## 1D

### Poisson with heterogeneous coefficient, FD and FCFV (DR and AR-DR)
`1D/Poisson1D_FDM_FCFV.jl`
![](./img/BasicDyRel.png)
![](./img/BasicDyRel_vs_ARDR.png)

### Nonlinear Poisson
`1D/Poisson1D_NonLinear.jl` — shear-thinning coefficient, relaxed between DR iterations (AR-DR).
![](./img/Poisson1D_NonLinear.png)

### Hydro-chemical model of eclogitisation
`1D/HydroChemical1D_Eclogitisation.jl` — fluid pressure diffusion coupled with a pressure-dependent reaction (look-up table), time-dependent.
![](./img/HydroChemical1D_Eclogitisation.gif)

## 2D

FD models based on the PHDR and DR methods: compressible/incompressible deformation, frictional plasticity, two-phase flow.

### Incompressible Stokes, inclusion of Räss et al. (2022)
`2D/Mechanics2D_Stokes_CompareRaess22.jl`
![](./img/Mechanics2D_Stokes_CompareRaess22.png)

### Incompressible Stokes, multiple inclusions (Appendix B)
`2D/Mechanics2D_Stokes_MultipleInclusions.jl` — 10 weak (10⁻³) and strong (10³) inclusions, no smoothing.
![](./img/Mechanics2D_Stokes_MultipleInclusions.png)

### Compressible Stokes, inclusion
`2D/Mechanics2D_CompressibleInclusion.jl`
![](./img/Mechanics2D_CompressibleInclusion.png)

### Compressible visco-elastic layer (Moulas et al., 2019)
`2D/Mechanics2D_CompressibleConservativeMoulas19.jl` — three formulations of the continuity equation compared with the analytical solution, time-dependent.
![](./img/Mechanics2D_CompressibleConservativeMoulas19.gif)
![](./img/Mechanics2D_CompressibleConservativeMoulas19.png)

### Visco-elasto-viscoplastic shear banding
`2D/Mechanics2D_VEVP_ShearBands.jl` — pressure-dependent plasticity, time-dependent.
![](./img/Mechanics2D_VEVP_ShearBands.gif)

### Two-phase poro-viscous inclusion
`2D/TwoPhasesMechanics2D_PoroViscousInclusion.jl`
![](./img/TwoPhasesMechanics2D_PoroViscousInclusion.png)

## 3D

FD and FCFV models of incompressible Stokes flow with many inclusions of variable viscosity.

## FSAI preconditioner (option)

Most scripts (nonlinear Poisson, hydro-chemical, the 2D Stokes, visco-elasto-viscoplastic and two-phase models) take the keyword `precond`: `:jacobi` (default, the solver of the article) or `:fsai`, the factorised sparse approximate inverse `M = GᵀG` of DynamicRelaxationTools (`fsai_preconditioner!`), built from the same colour probing as the diagonal and applied as two stencil kernels per field. It is not the default: it helps on some examples and not on others.

![FSAI vs Jacobi](img/FSAI_benefit.png)

Ratios FSAI/Jacobi at the default resolution of each example (bars) and at a higher one (diamonds), CPU, one core:
- FSAI pays off where the error is spread over the domain: the hydro-chemical model and the visco-elasto-viscoplastic shear bands (0.64–0.66 of the iterations, 0.65–0.79 of the time), and the incompressible inclusion problems, increasingly with resolution (multiple inclusions: 0.70 of the iterations at 128², 0.62 at 256²; Räss et al. inclusion: 0.85 at 255², 0.50 at 511², where it is also faster in time). On the nonlinear Poisson problem the iteration count is sensitive to the frequent preconditioner updates (AR-DR restarts): no gain at ncx = 800, 0.32 of the iterations and of the time at ncx = 3200.
- Jacobi is better where the Powell-Hestenes pressure corrections, jumps at a single inclusion or layer, dominate: compressible inclusion (tolerance 10⁻⁹), two-phase inclusion and compressible layer (1.2–1.9 times the iterations). Jacobi damps these stiff, localised modes faster, although FSAI's spectrum is better.
- With plasticity, the visco-elasto-viscoplastic run converges to a slightly different shear-band solution than with Jacobi (maximum τII within 0.2 %, pressure within 0.5 %), at any tolerance: the localised problem is not unique, and the preconditioner changes which solution the iterations reach (Jacobi run through the FSAI code reproduces the Jacobi solution to 10⁻¹³).
- An FSAI iteration costs 1.0–1.35 times a Jacobi iteration here (two stencil kernels per field), 1.5 times in the compressible layer, which rebuilds the preconditioner at every Powell-Hestenes iteration.

## Quickstart
1. Clone/Download the repository
2. Open the folder in a dedicated VScode window
3. Open Julia's REPL and type to switch to package mode: `]`
5. Install all necessary dependencies, type: `instantiate`

Each script saves its figure (or animation) in `img/`.

## Known issues
Stopping test of the incompressible Stokes scripts (`2D/Mechanics2D_Stokes_CompareRaess22.jl`, `2D/Mechanics2D_Stokes_MultipleInclusions.jl`): the initial guess is zero in the interior with pure shear on the boundaries, so the initial residual, the reference of the relative test, is concentrated in the boundary cells. The solves stop early: errors of the solution 30 to 180 times the tolerance (10⁻⁶), against runs converged to 10⁻⁹. They are kept as they are, since their iteration counts are those of the article. A pure-shear guess with the reference taken after `nout` iterations fixes it for the Räss et al. (2022) inclusion (about 3 times the iterations), but makes the `:fixed` inner solves of the multiple inclusions diverge.

Some script rely on [ParallelStencil](https://github.com/omlins/ParallelStencil.jl). Scripts that initialize ParallelStencil in 2D and scripts that used 3D cannot be run within the same Julia session because of the macro-based design of ParallelStencil. Instead, Julia needs to be restarted to account for the differrent macros in 2D and 3D.
