# 2D Stokes with multiple inclusions (Duretz et al., 2026, Appendix B): Powell-Hestenes + dynamic relaxation

# Initialisation
using Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)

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
    # Deviatoric stress + PH penalty
    Txx   .= 2.0.*ηc.*Exx .+ γ.*∇V
    Tyy   .= 2.0.*ηc.*Eyy .+ γ.*∇V
    Txy   .= 2.0.*ηv.*Exy
    # Residuals
    Rx    .= .-(Pt[2:end,:] .- Pt[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy
    Ry    .= .-(Pt[:,2:end] .- Pt[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx
    return nothing
end
# DynamicRelaxationTools interface
Residual_Stokes2D_DR!(R, X, A, p) = Residual_Stokes2D!(R[1], R[2], parent(X[1]), parent(X[2]), A, p)

@views function preconditioner_and_λmax(Vx, Vy, A, p; k=20)
    X    = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1])
    Rw   = (zeros(size(X[1])), zeros(size(X[2])))
    pc   = diagonal_preconditioner(Residual_Stokes2D_DR!, Rw, X, A, p; base=:zero)
    λmax = λmax_lanczos(Residual_Stokes2D_DR!, Rw, X, A, p; D=pc.D, k, base=:zero, bound=:ritz).λmax
    return copy(pc.P[1]), copy(pc.P[2]), λmax
end

# FSAI preconditioner (DynamicRelaxationTools): coefficients and λmax of G A Gᵀ
function fsai_and_λmax(res!, R, X, A, p; k=20)
    Mf = FSAIPreconditioner(R, X)
    fsai_preconditioner!(Mf, res!, R, X, A, p; base=:zero)
    return Mf, λmax_lanczos(res!, R, X, A, p; M=Mf, k, base=:zero, bound=:ritz).λmax
end

# Table B1: x0, y0, r, weak (true) / strong (false)
const INCLUSIONS = (
    ( 0.0 ,  0.0, 0.2 , true ),
    ( 0.2 ,  0.4, 0.09, false),
    (-0.3 ,  0.4, 0.05, false),
    (-0.4 , -0.3, 0.08, true ),
    ( 0.0 , -0.2, 0.08, false),
    (-0.3 ,  0.2, 0.1 , true ),
    ( 0.4 , -0.2, 0.07, false),
    ( 0.3 , -0.4, 0.08, true ),
    ( 0.35,  0.2, 0.07, true ),
    (-0.1 , -0.4, 0.07, false),
)

function viscosity!(η, x, y, η0, ηw, ηs)
    η .= η0
    for (x0, y0, r, weak) in INCLUSIONS
        η[(x .- x0).^2 .+ (y' .- y0).^2 .< r^2] .= weak ? ηw : ηs
    end
    return η
end

# 2D Stokes routine
@views function Stokes2D(; ncx=128, ncy=128, c_fact=0.5, 𝐶=0.99, nout=100, ph_inner=:fixed, σ_inner=0.3, rel_drop=0.3, ϵ=1e-6, iterMax=500_000, show=true, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    # Physics
    Lx, Ly  = 1.0, 1.0  # domain size
    η0      = 1.0  # matrix viscosity
    ηw, ηs  = 1e-3, 1e3  # weak and strong inclusion viscosities
    εbg     =-1.0  # background pure shear strain rate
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
    # Initialisation
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    # Sharp viscosity field on centres and vertices (no smoothing)
    viscosity!(ηc, xc, yc, η0, ηw, ηs)
    viscosity!(ηv, xv, yv, η0, ηw, ηs)
    # Powell-Hestenes penalty
    γ = ph_penalty(ηc)
    # Fields and parameters needed by the residual function
    A = (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv)
    p = (; Δx, Δy, γ)
    # Diagonal preconditioner and maximum eigenvalue
    PCx, PCy, λmax = preconditioner_and_λmax(Vx, Vy, A, p)
    if precond === :fsai     # FSAI preconditioner (DynamicRelaxationTools): coefficients, λmax of G A Gᵀ
        Mf, λmax = fsai_and_λmax(Residual_Stokes2D_DR!, (zero(Rx), zero(Ry)), (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), A, p)
    end
    # DR parameters
    dr = DRParams(; c_fact, 𝐶, nout)
    ph = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(dr, λmax)
    # Initial condition: pure shear on the boundaries
    Vx     .=   εbg.*xv .+ 0 .*yce'
    Vy     .= 0 .*xce .- εbg.*yv'
    Vx[2:end-1,:] .= 0
    Vy[:,2:end-1] .= 0
    # Iteration loop
    # Stopping (ϵ*sc.err is the error): (Vx, Vy, ∇V), reference at the first check
    sc_g = StoppingCriterion(; rtol=ϵ, measures=:rel)
    iter=0; err_glob=1.0; err_PT=1.0; ePt=1.0; err_evo_V=Float64[]; err_evo_P=Float64[]; err_evo_it=Int[]
    t_loop = @elapsed for itPH = 1:200
        if (err_glob<ϵ) break end
        (!isfinite(err_glob) || err_glob > 1e3) && (@warn "diverged at itPH = $itPH"; break)
        # DR tolerance
        ph_begin!(ph, err_glob, ePt, ϵ)
        err_PT = err_glob
        itPT   = 0
        while (!ph.converged && err_glob>ϵ && iter<=iterMax)
            iter  += 1
            itPT  += 1
            # Residuals
            Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
            if precond === :jacobi
                # λmin update
                update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), (PCx, PCy), iter)
                # Damping + preconditioning
                ∂Vx∂τ .= dr.β.*∂Vx∂τ .+ Rx./PCx
                ∂Vy∂τ .= dr.β.*∂Vy∂τ .+ Ry./PCy
                # DR updates
                Vx[2:end-1,2:end-1] .+= dr.α.*∂Vx∂τ
                Vy[2:end-1,2:end-1] .+= dr.α.*∂Vy∂τ
            else
                update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), Mf, iter)
                dr_update!((Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), (∂Vx∂τ, ∂Vy∂τ), (Rx, Ry), Mf, dr)
            end
            # Residual check
            if itPT==1 || mod(iter, nout)==0
                # Reference
                if itPH==1 && itPT==1
                    set_reference!(sc_g, (Rx .- ((γ.*∇V)[2:end,:] .- (γ.*∇V)[1:end-1,:])./Δx,
                                          Ry .- ((γ.*∇V)[:,2:end] .- (γ.*∇V)[:,1:end-1])./Δy, ∇V))
                end
                # Errors
                err_glob = ϵ*residual_error!(sc_g, (Rx, Ry, ∇V))
                err_PT   = max(sc_g.rel[1], sc_g.rel[2])
                ePt      = sc_g.rel[3]
                # Inexact PH: stop the DR solve?
                ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), ph.balanced ? penalty_jump_norm(γ.*∇V, Δx, Δy) : 0.0)
                push!(err_evo_V, err_PT); push!(err_evo_P, ePt); push!(err_evo_it, iter)
            end
        end
        @printf("itPH = %03d iter = %06d iter/nx = %04d, err = %1.3e norm[V=%1.3e, ∇V=%1.3e], λmin = %1.3e\n",
                itPH, iter, iter/ncx, err_glob, err_PT, ePt, dr.λmin)
        Pt .+= γ.*(.-∇V)
        invalidate!(dr)
    end
    @printf("%s: λmax = %1.3e, %d iterations, iter/nx = %.1f, %.2f s (%.2f μs/iteration)\n",
            precond, λmax, iter, iter/ncx, t_loop, 1e6*t_loop/iter)

    # Plotting
    if show
        Vxc  = 0.5.*(Vx[1:end-1,2:end-1] .+ Vx[2:end,2:end-1])
        Vyc  = 0.5.*(Vy[2:end-1,1:end-1] .+ Vy[2:end-1,2:end])
        fig  = Figure(size=(900, 750))
        ax1  = Axis(fig[1, 1], aspect=DataAspect(), title=L"$P$", xlabel=L"$x$", ylabel=L"$y$")
        hm   = heatmap!(ax1, xc, yc, Pt, colormap=:inferno); Colorbar(fig[1, 2], hm)
        ax2  = Axis(fig[1, 3], aspect=DataAspect(), title=L"$\Vert V \Vert$", xlabel=L"$x$", ylabel=L"$y$")
        hm   = heatmap!(ax2, xc, yc, sqrt.(Vxc.^2 .+ Vyc.^2), colormap=:inferno); Colorbar(fig[1, 4], hm)
        ax3  = Axis(fig[2, 1], aspect=DataAspect(), title=L"$\log_{10}\,\eta$", xlabel=L"$x$", ylabel=L"$y$")
        hm   = heatmap!(ax3, xc, yc, log10.(ηc), colormap=:inferno); Colorbar(fig[2, 2], hm)
        ax4  = Axis(fig[2, 3], title="Convergence", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}$ error")
        lines!(ax4, err_evo_it./ncx, log10.(err_evo_V), label=L"$V$")
        lines!(ax4, err_evo_it./ncx, log10.(err_evo_P), label=L"$P$")
        hlines!(ax4, log10(ϵ), color=:black, linestyle=:dash, label="Tolerance")
        axislegend(ax4)
        isinteractive() && display(fig)
        save(joinpath(@__DIR__, "..", "img", "Mechanics2D_Stokes_MultipleInclusions.png"), fig, px_per_unit=2)
    end
    return (; iter, ncx, λmax, Pt=copy(Pt), err_glob, t_loop)
end

Stokes2D()
