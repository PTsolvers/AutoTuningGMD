# 2D two-phase poro-viscous inclusion: Powell-Hestenes + dynamic relaxation

# Initialisation
using Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Macros
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) )

# Residuals
@views function Residual_TwoPhases!(RVx, RVy, RPf, Vx, Vy, Pf, A, p)
    (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, RPt, qDx, qDy, ∇qD, ηc, ηv, ηb, ϕ, γ_eff) = A
    (; Δx, Δy, k_ηf0) = p
    # Boundaries
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    Pf[1,:] .= Pf[2,:]; Pf[end,:] .= Pf[end-1,:]
    Pf[:,1] .= Pf[:,2]; Pf[:,end] .= Pf[:,end-1]
    # Darcy flux divergence
    qDx     .= -k_ηf0 .* diff(Pf[:,2:end-1], dims=1)/Δx
    qDy     .= -k_ηf0 .* diff(Pf[2:end-1,:], dims=2)/Δy
    ∇qD     .= diff(qDx, dims=1)/Δx .+ diff(qDy, dims=2)/Δy
    # Divergence
    ∇V      .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    # Deviatoric strain rate
    Exx     .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1.0/3.0.*∇V
    Eyy     .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1.0/3.0.*∇V
    Exy     .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    # "Deviatoric" stress
    RPt     .= .-∇V  .- (Pt.-Pf[2:end-1,2:end-1])./ηb./(1.0.-ϕ)
    Txx     .= 2.0.*ηc.*Exx .- γ_eff .* RPt
    Tyy     .= 2.0.*ηc.*Eyy .- γ_eff .* RPt
    Txy     .= 2.0.*ηv.*Exy
    # Residuals
    RVx     .= .-(Pt[2:end,:] .- Pt[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy
    RVy     .= .-(Pt[:,2:end] .- Pt[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx
    RPf     .= .-∇qD .+ (Pt.-Pf[2:end-1,2:end-1])./ηb./(1.0.-ϕ)
    return nothing
end

# DynamicRelaxationTools interface
Residual_V_DR!(R, X, A, p)  = Residual_TwoPhases!(R[1], R[2], A.W.RPf, parent(X[1]), parent(X[2]), A.Pf, A, p)
Residual_Pf_DR!(R, x, A, p) = Residual_TwoPhases!(A.W.RVx, A.W.RVy, R, A.Vx, A.Vy, parent(x), A, p)
# FSAI preconditioner (DynamicRelaxationTools): coefficients and λmax of G A Gᵀ
function fsai_and_λmax(res!, R, X, A, p; k=20)
    Mf = FSAIPreconditioner(R, X)
    fsai_preconditioner!(Mf, res!, R, X, A, p; base=:zero)
    return Mf, λmax_lanczos(res!, R, X, A, p; M=Mf, k, base=:zero, bound=:ritz).λmax
end

function preconditioner_and_λmax(res!, x, A, p; estimator=:lanczos, k=20)
    Rw = x isa Tuple ? map(xc -> zeros(size(xc)), x) : zeros(size(x))
    if estimator === :gershgorin
        g    = λmax_gershgorin(res!, Rw, x, A, p; base=:zero)
        PC, λmax = (x isa Tuple ? map(d -> abs.(d), g.D) : abs.(g.D)), g.λmax
    elseif estimator === :lanczos
        pc   = diagonal_preconditioner(res!, Rw, x, A, p; base=:zero)
        λmax = λmax_lanczos(res!, Rw, x, A, p; D=pc.D, k, base=:zero, bound=:ritz).λmax
        PC   = x isa Tuple ? map(copy, pc.P) : copy(pc.P)
    end
    return PC, λmax
end

# 2D Stokes routine
@views function Stokes2D(n; estimator=:lanczos, c_factV=0.9, c_factPf=0.9, 𝐶=0.99, nout=100, ph_inner=:balanced, σ_inner=0.3, rel_drop=1e-3, show=true, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    # Physics
    Lx, Ly   = 1.0, 1.0  # domain size
    radi     = 0.2  # inclusion radius
    η0       = 1.0  # viscous viscosity
    ηi       = 1e2  # inclusion viscosity
    εbg      = 1.0  # background strain-rate
    Ωη       = 2.0
    ϕi       = 1e-3
    k_ηf0    = 1e-3
    # Numerics
    ncx, ncy = n*31, n*31  # numerical grid resolution
    ϵ        = 1e-6  # tolerance
    iterMax  = 10000  # max number of iters
    # Preprocessing
    Δx, Δy   = Lx/ncx, Ly/ncy
    # Array initialisation
    ϕ        = ϕi.*ones(ncx  ,ncy  )
    ∇qD      = zeros(ncx  ,ncy  )
    qDx      = zeros(ncx+1,ncy  )
    qDy      = zeros(ncx  ,ncy+1)
    Pt       = zeros(ncx  ,ncy  )
    Pf       = zeros(ncx+2,ncy+2)
    ∇V       = zeros(ncx  ,ncy  )
    Vx       = zeros(ncx+1,ncy+2)
    Vy       = zeros(ncx+2,ncy+1)
    Exx      = zeros(ncx  ,ncy  )
    Eyy      = zeros(ncx  ,ncy  )
    Exy      = zeros(ncx+1,ncy+1)
    Txx      = zeros(ncx  ,ncy  )
    Tyy      = zeros(ncx  ,ncy  )
    Txy      = zeros(ncx+1,ncy+1)
    RVx      = zeros(ncx-1,ncy  )
    RVy      = zeros(ncx  ,ncy-1)
    RPt      = zeros(ncx  ,ncy  )
    RPf      = zeros(ncx  ,ncy  )
    RVx0     = zeros(ncx-1,ncy  )
    RVy0     = zeros(ncx  ,ncy-1)
    RPf0     = zeros(ncx  ,ncy  )
    ∂Vx∂τ    = zeros(ncx-1,ncy  )
    ∂Vy∂τ    = zeros(ncx  ,ncy-1)
    ∂Pf∂τ    = zeros(ncx  ,ncy  )
    ηb       = zeros(ncx  ,ncy  )
    ηc       = zeros(ncx  ,ncy  )
    ηv       = zeros(ncx+1,ncy+1)
    ηc_sharp = zeros(ncx  ,ncy  )
    ηv_sharp = zeros(ncx+1,ncy+1)
    # Initialisation
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    # Circular inclusion
    ηv_sharp .= η0; ηv_sharp[xv.^2 .+ (yv').^2 .< radi^2] .= ηi
    ηc_sharp .= η0; ηc_sharp[xc.^2 .+ (yc').^2 .< radi^2] .= ηi
    # Harmonic averaging mimicking PIC interpolation
    ηc    .= av4_harm(ηv_sharp)
    ηv[2:end-1,2:end-1] .= av4_harm(ηc_sharp)
    # Bulk viscosity
    ηb    .= ηc.*Ωη
    # Powell-Hestenes penalty
    γ_eff = ph_penalty(ηc; γ_phy=ηb.*(1 .- ϕ))
    # Fields and parameters needed by the residual functions
    W = (; RVx=zeros(ncx-1,ncy), RVy=zeros(ncx,ncy-1), RPf=zeros(ncx,ncy))  # work arrays
    A = (; Vx, Vy, Pt, Pf, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, RPt, qDx, qDy, ∇qD, ηc, ηv, ηb, ϕ, γ_eff, W)
    p = (; Δx, Δy, k_ηf0)
    # Diagonal preconditioners and maximum eigenvalues
    (PCx, PCy), λmaxV = preconditioner_and_λmax(Residual_V_DR!, (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), A, p; estimator)
    PCPf,       λmaxPf = preconditioner_and_λmax(Residual_Pf_DR!, Pf[2:end-1,2:end-1], A, p; estimator)
    if precond === :fsai     # FSAI preconditioners (DynamicRelaxationTools): coefficients, λmax of G A Gᵀ, for each block
        MfV,  λmaxV  = fsai_and_λmax(Residual_V_DR!, (zero(RVx), zero(RVy)), (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), A, p)
        MfPf, λmaxPf = fsai_and_λmax(Residual_Pf_DR!, zero(RPf), Pf[2:end-1,2:end-1], A, p)
    end
    # DR parameters, one set per block
    drV  = DRParams(; c_fact=c_factV,  𝐶, nout)
    drPf = DRParams(; c_fact=c_factPf, 𝐶, nout)
    ph   = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(drV,  λmaxV )
    set_λmax!(drPf, λmaxPf)
    @show λmaxV, λmaxPf
    # Initial condition
    Vx     .=   εbg.*xv .+    0*yce'
    Vy     .=     0*xce .- εbg.*yv'
    Vx[2:end-1,:]       .= 0  # ensure non zero initial pressure residual
    Vy[:,2:end-1]       .= 0  # ensure non zero initial pressure residual
    Pf[2:end-1,2:end-1] .= 1e-3
    # Iteration loop
    # Stopping (ϵ*sc.err is the error), references at the first check
    sc_g  = StoppingCriterion(; rtol=ϵ, measures=:rel)  # global: (Vx, Vy, Pf, Pt) after the PH update
    sc_dr = StoppingCriterion(; rtol=ϵ, measures=:rel)  # DR solves: (Vx, Vy, Pf)
    iter=1; err_glob=1.0; ePt=1.0; err_evo_V=[]; err_evo_Pt=[]; err_evo_Pf=[]; err_evo_it=[]
    t_loop = @elapsed for itPH = 1:50
        if (err_glob<ϵ) break end
        # Set tolerance of the DR solve
        ph_begin!(ph, err_glob, ePt, ϵ)
        err_PT = err_glob
        itPT   = 0
        while (!ph.converged && err_glob>ϵ && itPT<=iterMax)
            itPT     += 1
            # Residuals
            Residual_TwoPhases!(RVx, RVy, RPf, Vx, Vy, Pf, A, p)
            if precond === :jacobi
                # λmin update
                update_dr_parameters!(drV,  (RVx, RVy), (RVx0, RVy0), (∂Vx∂τ, ∂Vy∂τ), (PCx, PCy), iter)
                update_dr_parameters!(drPf, RPf,        RPf0,         ∂Pf∂τ,          PCPf,       iter)
                # Damping-pongs + preconditioning
                ∂Vx∂τ   .= drV.β .*∂Vx∂τ .+ RVx./PCx  # Achtung
                ∂Vy∂τ   .= drV.β .*∂Vy∂τ .+ RVy./PCy
                ∂Pf∂τ   .= drPf.β.*∂Pf∂τ .+ RPf./PCPf
                # PT updates
                Vx[2:end-1,2:end-1] .+= drV.α .*∂Vx∂τ
                Vy[2:end-1,2:end-1] .+= drV.α .*∂Vy∂τ
                Pf[2:end-1,2:end-1] .+= drPf.α.*∂Pf∂τ
            else
                update_dr_parameters!(drV,  (RVx, RVy), (RVx0, RVy0), (∂Vx∂τ, ∂Vy∂τ), MfV,  iter)
                update_dr_parameters!(drPf, RPf,        RPf0,         ∂Pf∂τ,          MfPf, iter)
                dr_update!((Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), (∂Vx∂τ, ∂Vy∂τ), (RVx, RVy), MfV, drV)
                dr_update!(Pf[2:end-1,2:end-1], ∂Pf∂τ, RPf, MfPf, drPf)
            end
            # Residual check
            if itPT==1 || mod(iter, nout)==0
                # Pressure residual after the PH update
                RPtc = RPt .* (1 .- γ_eff ./ ηb ./ (1 .- ϕ))
                # Reference
                if itPH==1 && itPT==1
                    set_reference!(sc_g, (norm(RVx .+ (γ_eff[2:end,:].*RPt[2:end,:] .- γ_eff[1:end-1,:].*RPt[1:end-1,:])./Δx),
                                          norm(RVy .+ (γ_eff[:,2:end].*RPt[:,2:end] .- γ_eff[:,1:end-1].*RPt[:,1:end-1])./Δy),
                                          norm(RPf), norm(RPtc)))
                end
                # Error of the DR unknowns
                err_PT   = ϵ*residual_error!(sc_dr, (RVx, RVy, RPf))
                err_glob = ϵ*residual_error!(sc_g, (RVx, RVy, RPf .+ γ_eff.*RPt./ηb./(1 .- ϕ), RPtc))
                ePt      = sc_g.rel[4]
                # Inexact PH: stop the DR solve? (V and Pf residuals both jump at the PH update)
                ph_check!(ph, err_PT, (hypot(norm(RVx), norm(RVy)), norm(RPf)),
                          ph.balanced ? (penalty_jump_norm(γ_eff.*RPt, Δx, Δy), norm(γ_eff.*RPt./ηb./(1 .- ϕ))) : (0.0, 0.0))
                push!(err_evo_V, max(sc_g.rel[1], sc_g.rel[2])); push!(err_evo_Pt, ePt); push!(err_evo_Pf, sc_dr.rel[3]); push!(err_evo_it, iter)
            end
            iter += 1
        end
        @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e norm[V=%1.3e, RPt=%1.3e, RPf=%1.3e] \n", itPH, iter, iter/ncx, err_glob, err_evo_V[end], err_evo_Pt[end], err_evo_Pf[end])
        Pt .+= γ_eff.*RPt
        invalidate!(drV); invalidate!(drPf)
    end

    @printf("%s: λmax = (%1.3e, %1.3e), %d iterations, iter/nx = %.1f, %.2f s (%.2f μs/iteration)\n",
            precond, λmaxV, λmaxPf, iter, iter/ncx, t_loop, 1e6*t_loop/iter)
    show || return (; iter, ncx, λmaxV, λmaxPf, err_glob, t_loop)
    # Plotting
    fig = Figure(size=(900, 750))
    ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=L"$P_f$", xlabel=L"$x$", ylabel=L"$y$")
    hm  = heatmap!(ax1, xc, yc, Pf[2:end-1,2:end-1], colormap=:inferno); Colorbar(fig[1, 2], hm)
    ax2 = Axis(fig[1, 3], aspect=DataAspect(), title=L"$P_t$", xlabel=L"$x$", ylabel=L"$y$")
    hm  = heatmap!(ax2, xc, yc, Pt, colormap=:inferno); Colorbar(fig[1, 4], hm)
    ax3 = Axis(fig[2, 1], title="Convergence", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}$ error")
    lines!(ax3, Float64.(err_evo_it)./ncx, log10.(Float64.(err_evo_V )), label=L"$V$" )
    lines!(ax3, Float64.(err_evo_it)./ncx, log10.(Float64.(err_evo_Pt)), label=L"$P_t$")
    lines!(ax3, Float64.(err_evo_it)./ncx, log10.(Float64.(err_evo_Pf)), label=L"$P_f$")
    hlines!(ax3, log10(ϵ), color=:black, linestyle=:dash, label="Tolerance")
    axislegend(ax3)
    ax4 = Axis(fig[2, 3], aspect=DataAspect(), title=L"$\log_{10}\,\eta$", xlabel=L"$x$", ylabel=L"$y$")
    hm  = heatmap!(ax4, xc, yc, log10.(ηc), colormap=:inferno); Colorbar(fig[2, 4], hm)
    isinteractive() && display(fig)
    save(joinpath(@__DIR__, "..", "img", "TwoPhasesMechanics2D_PoroViscousInclusion.png"), fig, px_per_unit=2)

    @show iter/ncx
    n   = length(ηc)
    @show η_h = 1.0 / sum(1.0/n ./ηc)
    @show η_g = exp( sum( 1.0/n*log.(ηc)))
    @show η_a = mean(ηc)

    return (; iter, ncx, λmaxV, λmaxPf, err_glob, t_loop)
end

n = 8
Stokes2D(n)
