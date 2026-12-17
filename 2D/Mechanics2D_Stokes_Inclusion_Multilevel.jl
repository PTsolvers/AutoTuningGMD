# 2D Stokes inclusions: Powell-Hestenes + dynamic relaxation with a matrix-free multilevel preconditioner (toy code).
#   setup   = :single    inclusion of Räss et al. (2022)
#           = :multiple  multiple inclusions (Duretz et al., 2026, Appendix B)
# The coarse levels re-use the residual function on coarser grids (rediscretisation, viscosity coarsened by harmonic
# averaging), so no matrix is assembled or stored: each level holds its fields, its probed diagonal and a few work arrays.
#   precond = :jacobi  diagonal preconditioner (the solver of the article)
#           = :bpx     Bramble-Pasciak-Xu (BPX, 1990) additive multilevel preconditioner: B r = Σ_ℓ P_ℓ D_ℓ⁻¹ R_ℓ r,
#                      restriction, scaling by the level diagonals and prolongation only (no coarse operator applied)
#           = :vcycle  symmetric multigrid V-cycle, damped-Jacobi smoothing on every level
# Prolongation: component-wise linear on the staggered grid (normal direction: faces, tangential: cell centres);
# restriction: its transpose / 4 (full weighting). Both multilevel preconditioners are symmetric positive definite, so
# DR runs with them as with Jacobi (AR-DR here: only λmax of the preconditioned operator is needed).

# Initialisation
using Printf, Statistics, LinearAlgebra, Random, DynamicRelaxationTools
using ParallelStencil, ParallelStencil.FiniteDifferences2D
@init_parallel_stencil(Threads, Float64, 2)
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Macros
@views    av(A) = 0.25*(A[1:end-1,1:end-1].+A[2:end,1:end-1].+A[1:end-1,2:end].+A[2:end,2:end])
@views av2x2_harm(A) = 1.0./( 0.25.*(1.0./A[1:2:end-1,1:2:end-1].+1.0./A[2:2:end,1:2:end-1].+1.0./A[1:2:end-1,2:2:end].+1.0./A[2:2:end,2:2:end]) )
@views av2x2(A) = 0.25.*(A[1:2:end-1,1:2:end-1].+A[2:2:end,1:2:end-1].+A[1:2:end-1,2:2:end].+A[2:2:end,2:2:end])

# smoothing from Raess et al 2022
@parallel function smooth!(A2::Data.Array, A::Data.Array, fact::Data.Number)
    @inn(A2) = @inn(A) + 1.0/4.1/fact*(@d2_xi(A) + @d2_yi(A))
    return
end

# Momentum residual of the DR loop
@views function Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
    (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv) = A
    (; Δx, Δy, γ) = p
    # Boundaries
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    # Divergence
    ∇V    .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    # Deviatoric strain rate
    Exx   .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1.0/3.0.*∇V
    Eyy   .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1.0/3.0.*∇V
    Exy   .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    # Deviatoric stress
    Txx   .= 2.0.*ηc.*Exx .+ γ.*∇V
    Tyy   .= 2.0.*ηc.*Eyy .+ γ.*∇V
    Txy   .= 2.0.*ηv.*Exy
    # Residuals
    Rx    .= (.-(Pt[2:end,:] .- Pt[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy)
    Ry    .= (.-(Pt[:,2:end] .- Pt[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx)
    return nothing
end
# DynamicRelaxationTools interface
Residual_Stokes2D_DR!(R, X, A, p) = Residual_Stokes2D!(R[1], R[2], parent(X[1]), parent(X[2]), A, p)

@views function preconditioner_and_λmax(Vx, Vy, A, p; k=20)
    X  = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1])
    Rw = (zeros(size(X[1])), zeros(size(X[2])))
    pc   = diagonal_preconditioner(Residual_Stokes2D_DR!, Rw, X, A, p; base=:zero)
    λmax = λmax_lanczos(Residual_Stokes2D_DR!, Rw, X, A, p; D=pc.D, k, base=:zero, bound=:ritz).λmax
    return copy(pc.P[1]), copy(pc.P[2]), λmax
end

# ------------------------------------------------------------------------------------------------ multilevel (matrix free)
# 1D transfers along one grid line. Faces ("normal" direction): m coarse cells, interior faces 1..m-1 -> fine 1..2m-1,
# boundary faces fixed (correction 0). Cell centres ("tangential" direction): m -> 2m, free-slip mirror at the walls.
function prolong_normal!(f, c)
    m = length(c) + 1
    @inbounds for I in 1:m-1; f[2I] = c[I]; end
    @inbounds for I in 1:m;   f[2I-1] = 0.5*(I > 1 ? c[I-1] : 0.0) + 0.5*(I < m ? c[I] : 0.0); end
end
function restrict_normal!(c, f)                                       # transpose of prolong_normal!
    @inbounds for I in eachindex(c); c[I] = f[2I] + 0.5*f[2I-1] + 0.5*f[2I+1]; end
end
function prolong_tangential!(f, c)
    m = length(c)
    @inbounds for J in 1:m
        f[2J-1] = 0.75*c[J] + 0.25*c[max(J-1, 1)]
        f[2J]   = 0.75*c[J] + 0.25*c[min(J+1, m)]
    end
end
function restrict_tangential!(c, f)                                   # transpose of prolong_tangential!
    m = length(c)
    @inbounds for J in 1:m
        c[J] = 0.75*(f[2J-1] + f[2J]) + 0.25*(J > 1 ? f[2J-2] : f[1]) + 0.25*(J < m ? f[2J+1] : f[2m])
    end
end
# 2D: Vx is normal in x (dim 1), tangential in y (dim 2); Vy the opposite. tmp: coarse in one direction, fine in the other
@views function prolong_component!(f, c, tmp, normal_dim)
    if normal_dim == 1
        for i in axes(c, 1); prolong_tangential!(tmp[i, :], c[i, :]); end
        for j in axes(f, 2); prolong_normal!(f[:, j], tmp[:, j]); end
    else
        for j in axes(c, 2); prolong_tangential!(tmp[:, j], c[:, j]); end
        for i in axes(f, 1); prolong_normal!(f[i, :], tmp[i, :]); end
    end
end
@views function restrict_component!(c, f, tmp, normal_dim)           # (prolongation)ᵀ / 4: full weighting
    if normal_dim == 1
        for j in axes(f, 2); restrict_normal!(tmp[:, j], f[:, j]); end
        for i in axes(c, 1); restrict_tangential!(c[i, :], tmp[i, :]); end
    else
        for i in axes(f, 1); restrict_normal!(tmp[i, :], f[i, :]); end
        for j in axes(c, 2); restrict_tangential!(c[:, j], tmp[:, j]); end
    end
    c .*= 0.25
end

"One level: fields of the residual (zero pressure: the operator only), probed diagonal, damping ω, work arrays."
@views function Level(ncx, ncy, Δx, Δy, ηc, γ; ηv_fine=nothing)
    ηv  = zeros(ncx+1, ncy+1); ηv[2:end-1,2:end-1] .= av(ηc)
    ηv_fine === nothing || (ηv .= ηv_fine)                              # fine level: the vertex viscosity of the problem
    A   = (; Pt=zeros(ncx,ncy), ∇V=zeros(ncx,ncy), Exx=zeros(ncx,ncy), Eyy=zeros(ncx,ncy), Exy=zeros(ncx+1,ncy+1),
             Txx=zeros(ncx,ncy), Tyy=zeros(ncx,ncy), Txy=zeros(ncx+1,ncy+1), ηc=copy(ηc), ηv)
    p   = (; Δx, Δy, γ=copy(γ))
    V   = (zeros(ncx+1, ncy+2), zeros(ncx+2, ncy+1))                     # correction (homogeneous boundary values)
    X   = (V[1][2:end-1, 2:end-1], V[2][2:end-1, 2:end-1])
    new = () -> (zeros(ncx-1, ncy), zeros(ncx, ncy-1))
    R, r, z, t = new(), new(), new(), new()
    pc  = diagonal_preconditioner(Residual_Stokes2D_DR!, R, X, A, p; base=:zero)
    λJ  = λmax_lanczos(Residual_Stokes2D_DR!, R, X, A, p; D=pc.D, k=20, base=:zero, bound=:safe).λmax
    tmp = (zeros(ncx÷2-1, ncy), zeros(ncx, ncy÷2-1))                     # coarse × fine work arrays (prolongation to this level)
    return (; ncx, ncy, A, p, V, X, R, r, z, t, D=map(copy, pc.P), ω=1/λJ, tmp)
end
"Hierarchy: halve the grid while possible, viscosity by harmonic averaging of 2 × 2 cells, penalty by averaging."
function hierarchy(ncx, ncy, Δx, Δy, ηc, ηv, γ; nmin=8)
    L = [Level(ncx, ncy, Δx, Δy, ηc, γ; ηv_fine=ηv)]
    while iseven(L[end].ncx) && iseven(L[end].ncy) && min(L[end].ncx, L[end].ncy) ÷ 2 >= nmin
        f = L[end]
        push!(L, Level(f.ncx÷2, f.ncy÷2, 2f.p.Δx, 2f.p.Δy, av2x2_harm(f.A.ηc), av2x2(f.p.γ)))
    end
    return L
end
"Ax = A x on level L (x interior tuple): A x = -R(x), zero pressure and boundary values."
function apply_A!(Ax, x, L)
    foreach(copyto!, L.X, x)
    Residual_Stokes2D_DR!(L.R, L.X, L.A, L.p)
    foreach((a, r) -> (a .= .-r), Ax, L.R)
end
prolong!(f, c, Lf)  = (prolong_component!(f[1], c[1], Lf.tmp[1], 1); prolong_component!(f[2], c[2], Lf.tmp[2], 2))
restrict!(c, f, Lf) = (restrict_component!(c[1], f[1], Lf.tmp[1], 1); restrict_component!(c[2], f[2], Lf.tmp[2], 2))
"BPX: z = Σ_ℓ P_ℓ D_ℓ⁻¹ R_ℓ r (restrict down, scale by the level diagonals, prolong up and accumulate)."
function bpx!(z, r, L)
    foreach(copyto!, L[1].r, r)
    for l in 1:length(L)-1; restrict!(L[l+1].r, L[l].r, L[l]); end
    foreach((zc, rc, d) -> (zc .= rc ./ d), L[end].z, L[end].r, L[end].D)
    for l in length(L)-1:-1:1
        prolong!(L[l].z, L[l+1].z, L[l])
        foreach((zc, rc, d) -> (zc .+= rc ./ d), L[l].z, L[l].r, L[l].D)
    end
    foreach(copyto!, z, L[1].z)
end
"Symmetric V-cycle from level l: ν damped-Jacobi sweeps before and after the coarse correction, νc on the coarsest."
function vcycle!(z, r, L, l; ν=2, νc=20)
    Ll = L[l]
    sweep!() = (apply_A!(Ll.t, z, Ll); foreach((zc, rc, tc, d) -> (zc .+= Ll.ω .* (rc .- tc) ./ d), z, r, Ll.t, Ll.D))
    foreach(zc -> fill!(zc, 0.0), z)
    if l == length(L)
        for _ in 1:νc; sweep!(); end
        return z
    end
    for _ in 1:ν; sweep!(); end
    apply_A!(Ll.t, z, Ll); foreach((tc, rc) -> (tc .= rc .- tc), Ll.t, r)            # residual of the level
    Lc = L[l+1]; restrict!(Lc.r, Ll.t, Ll)
    vcycle!(Lc.z, Lc.r, L, l+1; ν, νc)
    prolong!(Ll.t, Lc.z, Ll); foreach((zc, tc) -> (zc .+= tc), z, Ll.t)               # coarse correction
    for _ in 1:ν; sweep!(); end
    return z
end
"λmax of M A (M: the multilevel preconditioner) by power iterations, with a safety factor."
function λmax_MA(applyM!, L; k=60)
    v = (randn(MersenneTwister(1), size(L[1].r[1])), randn(MersenneTwister(2), size(L[1].r[2])))
    w = map(similar, v); Av = map(similar, v); λ = 0.0
    for _ in 1:k
        apply_A!(Av, v, L[1]); applyM!(w, Av)
        λ = sqrt(sum(norm(c)^2 for c in w)) / sqrt(sum(norm(c)^2 for c in v))
        foreach((vc, wc) -> (vc .= wc ./ λ), v, w)
    end
    return 1.1λ
end

# ------------------------------------------------------------------------------------------------ multiple inclusions
# Table B1: x0, y0, r, weak (true) / strong (false)
const INCLUSIONS = (
    ( 0.0 ,  0.0, 0.2 , true ), ( 0.2 ,  0.4, 0.09, false), (-0.3 ,  0.4, 0.05, false), (-0.4 , -0.3, 0.08, true ),
    ( 0.0 , -0.2, 0.08, false), (-0.3 ,  0.2, 0.1 , true ), ( 0.4 , -0.2, 0.07, false), ( 0.3 , -0.4, 0.08, true ),
    ( 0.35,  0.2, 0.07, true ), (-0.1 , -0.4, 0.07, false),
)
function viscosity!(η, x, y, η0, ηw, ηs)
    η .= η0
    for (x0, y0, r, weak) in INCLUSIONS
        η[(x .- x0).^2 .+ (y' .- y0).^2 .< r^2] .= weak ? ηw : ηs
    end
    return η
end

# ------------------------------------------------------------------------------------------------ 2D Stokes routine
# Jacobi: the solver of the article (λ-based damping, c_fact, nout as in the original scripts); multilevel: AR-DR (only λmax
# of M A is needed; the λmin estimate would need M⁻¹) with frequent checks (short solves)
@views function Stokes2D(; setup=:single, nc=256, precond=:vcycle, 𝐶=0.99, ardr=(precond !== :jacobi),
                          nout=(precond === :jacobi ? 100 : 10), c_fact=(setup === :single ? 0.7 : 0.5), ph_inner=:fixed,
                          σ_inner=0.3, rel_drop=(setup === :single ? 7e-3 : 0.3), nPH=500, show=false)
    setup   in (:single, :multiple)     || throw(ArgumentError("setup: :single or :multiple"))
    precond in (:jacobi, :bpx, :vcycle) || throw(ArgumentError("precond: :jacobi, :bpx or :vcycle"))
    # Physics
    if setup === :single     # Räss et al. (2022)
        Lx, Ly  = 10., 10.  # domain size
        r       = 1.0  # inclusion radius
        ηi      = 1e-3  # inclusion viscosity
        smooth  = 10  # like in Raess et al., 2022
    else                     # multiple inclusions (Appendix B)
        Lx, Ly  = 1., 1.  # domain size
        η0      = 1.0  # matrix viscosity
        ηw, ηs  = 1e-3, 1e3  # weak and strong inclusion viscosities
    end
    εbg     =-1.0  # background strain-rate
    # Numerics
    ncx, ncy = nc, nc  # numerical grid resolution (even: coarsening by 2)
    ϵ        = 1e-6  # tolerance
    iterMax  = 5e5  # max number of iters
    # Preprocessing
    Δx, Δy  = Lx/ncx, Ly/ncy
    # Array initialisation
    Pt      = zeros(ncx  ,ncy  )
    ∇V      = zeros(ncx  ,ncy  )
    Vx      = zeros(ncx+1,ncy+2)
    Vy      = zeros(ncx+2,ncy+1)
    Exx     = zeros(ncx  ,ncy  )
    Eyy     = zeros(ncx  ,ncy  )
    Exy     = zeros(ncx+1,ncy+1)
    Txx     = zeros(ncx  ,ncy  )
    Tyy     = zeros(ncx  ,ncy  )
    Txy     = zeros(ncx+1,ncy+1)
    Rx      = zeros(ncx-1,ncy  )
    Ry      = zeros(ncx  ,ncy-1)
    Rx0     = zeros(ncx-1,ncy  )
    Ry0     = zeros(ncx  ,ncy-1)
    ∂Vx∂τ   = zeros(ncx-1,ncy  )
    ∂Vy∂τ   = zeros(ncx  ,ncy-1)
    ηc      = zeros(ncx  ,ncy  )
    ηv      = zeros(ncx+1,ncy+1)
    ηc_sharp = zeros(ncx  ,ncy  )
    # Initialisation
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    (Xvx,Yvx) = ([x for x=xv,y=yce], [y for x=xv,y=yce])
    (Xvy,Yvy) = ([x for x=xce,y=yv], [y for x=xce,y=yv])
    if setup === :single
        # Circular inclusion, smoothed viscosity
        ηc_sharp .= 1.0; ηc_sharp[xc.^2 .+ (yc').^2 .< r^2] .= ηi
        ηc     .= ηc_sharp
        for ism=1:smooth
            @parallel smooth!(ηc, ηc_sharp, 1.0)
            ηc_sharp, ηc = ηc, ηc_sharp
        end
        ηv[2:end-1,2:end-1] = av(ηc)
    else
        # Sharp viscosity field on centres and vertices (no smoothing)
        viscosity!(ηc, xc, yc, η0, ηw, ηs)
        viscosity!(ηv, xv, yv, η0, ηw, ηs)
    end
    # Select penalty γ
    γ = ph_penalty(ηc)
    # Fields and parameters needed by the residual function
    A = (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv)
    p = (; Δx, Δy, γ)
    # Preconditioner and maximum eigenvalue of the preconditioned operator
    tsetup = @elapsed begin
        PCx, PCy, λmax = preconditioner_and_λmax(Vx, Vy, A, p)
        if precond === :jacobi
            applyM! = (z, r) -> (z[1] .= r[1] ./ PCx; z[2] .= r[2] ./ PCy)
        else
            Lv      = hierarchy(ncx, ncy, Δx, Δy, ηc, ηv, γ)
            applyM! = precond === :bpx ? (z, r) -> bpx!(z, r, Lv) : (z, r) -> vcycle!(z, r, Lv, 1)
            λmax    = λmax_MA(applyM!, Lv)
            @printf("%d levels (%d² ... %d²)\n", length(Lv), Lv[1].ncx, Lv[end].ncx)
        end
    end
    MR = (zero(Rx), zero(Ry))                                                  # preconditioned residual M R
    # DR parameters
    dr = DRParams(; c_fact, 𝐶, nout, ardr, nrestart=5)
    ph = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(dr, λmax)
    @show λmax, dr.Δτ
    # Initial condition
    Vx     .=   εbg.*Xvx
    Vy     .= .-εbg.*Yvy
    Vx[2:end-1,:] .= 0  # ensure non zero initial pressure residual
    Vy[:,2:end-1] .= 0  # ensure non zero initial pressure residual
    # Stopping (ϵ*sc.err is the error): global (Vx, Vy, ∇V), DR solves (Vx, Vy); references at the first check
    sc_g  = StoppingCriterion(; rtol=ϵ, measures=:rel)
    sc_dr = StoppingCriterion(; rtol=ϵ, measures=:rel)
    iter=0; err_glob=1.0; err_PT=1.0; ePt=1.0; err_evo_V=Float64[]; err_evo_P=Float64[]; err_evo_it=Int[]
    t_loop = @elapsed for itPH = 1:nPH
        if (err_glob<ϵ) break end
        # DR tolerance
        ph_begin!(ph, err_glob, ePt, ϵ)
        err_PT = err_glob
        itPT   = 0
        while (!ph.converged && err_glob>ϵ && iter<=iterMax)
            iter  += 1
            itPT  += 1
            # Residuals
            Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
            # λmin update (λ-based damping) or AR-DR coefficients (restart test on the momentum)
            update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), (PCx, PCy), iter)
            # Damping-pong + preconditioning
            applyM!(MR, (Rx, Ry))
            ∂Vx∂τ .= dr.β.*∂Vx∂τ .+ MR[1]
            ∂Vy∂τ .= dr.β.*∂Vy∂τ .+ MR[2]
            # PT updates
            Vx[2:end-1,2:end-1] .+= dr.α.*∂Vx∂τ
            Vy[2:end-1,2:end-1] .+= dr.α.*∂Vy∂τ
            # Residual check
            if itPT==1 || mod(iter, nout)==0
                # Reference
                if itPH==1 && itPT==1
                    set_reference!(sc_g, (Rx .- ((γ.*∇V)[2:end,:] .- (γ.*∇V)[1:end-1,:])./Δx,
                                          Ry .- ((γ.*∇V)[:,2:end] .- (γ.*∇V)[:,1:end-1])./Δy, ∇V))
                end
                # Velocity error
                err_PT   = ϵ*residual_error!(sc_dr, (Rx, Ry))
                err_glob = ϵ*residual_error!(sc_g, (Rx, Ry, ∇V))
                ePt      = sc_g.rel[3]
                # Inexact PH: stop the DR solve?
                ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), 0.0)
                push!(err_evo_V, err_PT); push!(err_evo_P, ePt); push!(err_evo_it, iter)
            end
        end
        @printf("itPH = %02d iter = %06d iter/nx = %05.1f, err = %1.3e norm[V=%1.3e, ∇V=%1.3e] \n", itPH, iter, iter/ncx, err_glob, err_PT, ePt)
        Pt .+= γ.*(.-∇V)
        invalidate!(dr)
    end
    err_glob > ϵ && @warn "not converged after $nPH Powell-Hestenes iterations (err = $err_glob)"
    @printf("%s, %s: λmax = %1.3e, %d iterations, iter/nx = %.1f, setup %.2f s, loop %.2f s (%.1f μs/iteration)\n",
            setup, precond, λmax, iter, iter/ncx, tsetup, t_loop, 1e6*t_loop/iter)

    # Plotting
    if show
        fig = Figure(size=(900, 750))
        ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=L"$P$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax1, xc, yc, Pt, colormap=:inferno); Colorbar(fig[1, 2], hm)
        ax2 = Axis(fig[1, 3], aspect=DataAspect(), title=L"$V_y$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax2, xc, yv, Vy[2:end-1,:], colormap=:inferno); Colorbar(fig[1, 4], hm)
        ax3 = Axis(fig[2, 1], aspect=DataAspect(), title=L"$\log_{10}\,\eta$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax3, xc, yc, log10.(ηc), colormap=:inferno); Colorbar(fig[2, 2], hm)
        ax4 = Axis(fig[2, 3], title="Convergence ($setup, $precond)", xlabel="DR iterations", ylabel=L"$\log_{10}$ error")
        lines!(ax4, err_evo_it, log10.(err_evo_V), label=L"$V$")
        lines!(ax4, err_evo_it, log10.(err_evo_P), label=L"$P$")
        hlines!(ax4, log10(ϵ), color=:black, linestyle=:dash, label="Tolerance")
        axislegend(ax4)
        isinteractive() && display(fig)
    end
    return (; iter, ncx, λmax, err_glob, tsetup, t_loop, Pt=copy(Pt), Vx=copy(Vx), Vy=copy(Vy))
end

# Compare the preconditioners
for setup in (:single, :multiple)
    res = Dict(pc => Stokes2D(; setup, nc=256, precond=pc) for pc in (:jacobi, :bpx, :vcycle))
    for pc in (:jacobi, :bpx, :vcycle)
        r = res[pc]
        @printf("%-8s %-7s: %6d iterations, setup %5.2f s, loop %6.2f s, ‖P - P_jacobi‖/‖P_jacobi‖ = %.1e\n", setup, pc, r.iter,
                r.tsetup, r.t_loop, norm(r.Pt .- res[:jacobi].Pt)/norm(res[:jacobi].Pt))
    end
end
