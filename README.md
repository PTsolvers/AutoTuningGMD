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

## Quickstart
1. Clone/Download the repository
2. Open the folder in a dedicated VScode window
3. Open Julia's REPL and type to switch to package mode: `]`
5. Install all necessary dependencies, type: `instantiate`

Each script saves its figure (or animation) in `img/`.

## Known issues
Stopping test of the incompressible Stokes scripts (`2D/Mechanics2D_Stokes_CompareRaess22.jl`, `2D/Mechanics2D_Stokes_MultipleInclusions.jl`): the initial guess is zero in the interior with pure shear on the boundaries, so the initial residual, the reference of the relative test, is concentrated in the boundary cells. The solves stop early: errors of the solution 30 to 180 times the tolerance (10⁻⁶), against runs converged to 10⁻⁹. They are kept as they are, since their iteration counts are those of the article. A pure-shear guess with the reference taken after `nout` iterations fixes it for the Räss et al. (2022) inclusion (about 3 times the iterations), but makes the `:fixed` inner solves of the multiple inclusions diverge.

Some script rely on [ParallelStencil](https://github.com/omlins/ParallelStencil.jl). Scripts that initialize ParallelStencil in 2D and scripts that used 3D cannot be run within the same Julia session because of the macro-based design of ParallelStencil. Instead, Julia needs to be restarted to account for the differrent macros in 2D and 3D.
