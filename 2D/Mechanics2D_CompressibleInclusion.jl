# 2D compressible Stokes inclusion: Powell-Hestenes + dynamic relaxation

# Initialisation
using Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))
# Macros
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) )
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)

# Momentum residual of the DR loop
@views function Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
    (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, Rp, ηc, ηv, ηb, γ_eff) = A
    (; Δx, Δy, comp) = p
    # Boundaries
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    # Divergence
    ∇V    .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    # Deviatoric strain rate
    Exx   .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1.0/3.0.*∇V
    Eyy   .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1.0/3.0.*∇V
    Exy   .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    # "Deviatoric" stress
    Rp    .= .-∇V .- comp*Pt./ηb
    Txx   .= 2.0.*ηc.*Exx .- γ_eff .* Rp
    Tyy   .= 2.0.*ηc.*Eyy .- γ_eff .* Rp
    Txy   .= 2.0.*ηv.*Exy
    # Residuals
    Rx    .= .-(Pt[2:end,:] .- Pt[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy
    Ry    .= .-(Pt[:,2:end] .- Pt[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx
    return nothing
end
# DynamicRelaxationTools interface
Residual_Stokes2D_DR!(R, X, A, p) = Residual_Stokes2D!(R[1], R[2], parent(X[1]), parent(X[2]), A, p)
# FSAI preconditioner (DynamicRelaxationTools): coefficients and λmax of G A Gᵀ
function fsai_and_λmax(res!, R, X, A, p; k=20)
    Mf = FSAIPreconditioner(R, X)
    fsai_preconditioner!(Mf, res!, R, X, A, p; base=:zero)
    return Mf, λmax_lanczos(res!, R, X, A, p; M=Mf, k, base=:zero, bound=:ritz).λmax
end

@views function preconditioner_and_λmax(Vx, Vy, A, p; estimator=:lanczos, k=20)
    X  = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1])
    Rw = (zeros(size(X[1])), zeros(size(X[2])))
    if estimator === :gershgorin
        g    = λmax_gershgorin(Residual_Stokes2D_DR!, Rw, X, A, p; base=:zero)
        PCx, PCy, λmax = abs.(g.D[1]), abs.(g.D[2]), g.λmax
    elseif estimator === :lanczos
        pc   = diagonal_preconditioner(Residual_Stokes2D_DR!, Rw, X, A, p; base=:zero)
        λmax = λmax_lanczos(Residual_Stokes2D_DR!, Rw, X, A, p; D=pc.D, k, base=:zero, bound=:ritz).λmax
        PCx, PCy = copy(pc.P[1]), copy(pc.P[2])
    end
    return PCx, PCy, λmax
end

# 2D Stokes routine
@views function Stokes2D(n; ph_inner = :balanced, σ_inner = 0.3, nout = 10, ardr = true, nrestart = 5, estimator = :lanczos,
                         c_fact = 0.5, 𝐶 = 0.99, maxit_nx = Inf, show = true, precond = :jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    # Physics
    Lx, Ly   = 1.0, 1.0  # domain size
    radi     = 0.2  # inclusion radius
    η0       = 1.0  # viscous viscosity
    ηi       = 1e2  # inclusion viscosity
    εbg      =-1.0  # background strain-rate
    comp     = true
    Ωη       = 2e3
    # Numerics
    ncx, ncy = n*31, n*31  # numerical grid resolution
    ϵ        = 1e-9  # tolerance
    iterMax  = 100000  # max number of iters
    rel_drop = 1e-3  # relative drop of velocity residual per PH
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
    Rp      = zeros(ncx  ,ncy  )
    Rx0     = zeros(ncx-1,ncy  )
    Ry0     = zeros(ncx  ,ncy-1)
    ∂Vx∂τ   = zeros(ncx-1,ncy  )
    ∂Vy∂τ   = zeros(ncx  ,ncy-1)
    ηb      = zeros(ncx  ,ncy  )
    ηc      = zeros(ncx  ,ncy  )
    ηv      = zeros(ncx+1,ncy+1)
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
    γ_eff = comp ? ph_penalty(ηc; γ_phy=ηb) : ph_penalty(ηc)
    # Fields and parameters needed by the residual function
    A = (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, Rp, ηc, ηv, ηb, γ_eff)
    p = (; Δx, Δy, comp)
    # Diagonal preconditioner and maximum eigenvalue
    PCx, PCy, λmax = preconditioner_and_λmax(Vx, Vy, A, p; estimator)
    if precond === :fsai     # FSAI preconditioner (DynamicRelaxationTools): coefficients, λmax of G A Gᵀ
        Mf, λmax = fsai_and_λmax(Residual_Stokes2D_DR!, (zero(Rx), zero(Ry)), (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), A, p)
    end
    # DR parameters
    dr = DRParams(; c_fact, 𝐶, nout, ardr, nrestart)
    ph = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(dr, λmax)
    # Initial condition
    Vx     .=   εbg.*xv .+    0*yce'
    Vy     .=     0*xce .- εbg.*yv'
    Vx[2:end-1,:] .= 0  # ensure non zero initial pressure residual
    Vy[:,2:end-1] .= 0  # ensure non zero initial pressure residual
    # Iteration loop
    # Stopping (ϵ*sc.err is the error)
    sc_g  = StoppingCriterion(; rtol=ϵ, measures=:rel)          # global: (Vx, Vy, Pt), reference at the first check
    sc_dr = StoppingCriterion(; rtol=ϵ, measures=(:rel, :abs))  # DR solves: min(relative, RMS) of (Vx, Vy)
    iter=1; err_glob=1.0; ePt=1.0; err_evo_V=[]; err_evo_P=[]; err_evo_it=[]
    ph_evo_it = Int[]; ph_evo_err = Float64[]  # global error at each PH iteration
    t_loop = @elapsed for itPH = 1:50
        if (err_glob<ϵ) break end
        (err_glob > 1e3 || !isfinite(err_glob)) && (@warn "diverged at itPH = $itPH"; break)
        iter > maxit_nx*ncx && (@warn "iteration cap reached at itPH = $itPH"; break)
        # DR tolerance
        ph_begin!(ph, err_glob, ePt, ϵ)
        err_PT = err_glob
        itPT = 0
        while (!ph.converged && err_glob>ϵ && itPT<=iterMax && iter <= maxit_nx*ncx)
            itPT   += 1
            # Residuals
            Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
            if precond === :jacobi
                # λmin or AR-DR coefficients
                update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), (PCx, PCy), iter)
                # Damping-pong + preconditioning
                ∂Vx∂τ .= dr.β.*∂Vx∂τ .+ Rx./PCx  # Achtung
                ∂Vy∂τ .= dr.β.*∂Vy∂τ .+ Ry./PCy
                # PT updates
                Vx[2:end-1,2:end-1] .+= dr.α.*∂Vx∂τ
                Vy[2:end-1,2:end-1] .+= dr.α.*∂Vy∂τ
            else
                update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), Mf, iter)
                dr_update!((Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), (∂Vx∂τ, ∂Vy∂τ), (Rx, Ry), Mf, dr)
            end
            # Residual check
            if itPT==1 || mod(iter, nout)==0
                # Pressure residual after the PH update
                Rpc = Rp .* (1 .- comp .* γ_eff ./ ηb)
                # Reference
                if itPH==1 && itPT==1
                    set_reference!(sc_g, (Rx .+ (γ_eff[2:end,:].*Rp[2:end,:] .- γ_eff[1:end-1,:].*Rp[1:end-1,:])./Δx,
                                          Ry .+ (γ_eff[:,2:end].*Rp[:,2:end] .- γ_eff[:,1:end-1].*Rp[:,1:end-1])./Δy, Rpc))
                end
                # Velocity error
                err_PT   = ϵ*residual_error!(sc_dr, (Rx, Ry))
                err_glob = ϵ*residual_error!(sc_g, (Rx, Ry, Rpc))
                ePt      = sc_g.rel[3]
                # Inexact PH: stop the DR solve?
                ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), ph.balanced ? penalty_jump_norm(γ_eff.*Rp, Δx, Δy) : 0.0)
                push!(err_evo_V, err_PT); push!(err_evo_P, ePt); push!(err_evo_it, iter)
            end
            iter += 1
        end
        push!(ph_evo_it, iter); push!(ph_evo_err, err_glob)
        @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e norm[V=%1.3e, Rp=%1.3e] \n", itPH, iter, iter/ncx, err_glob, err_PT, ePt)
        Pt .+= γ_eff.*Rp
        invalidate!(dr)
    end

    @printf("%s: λmax = %1.3e, %d iterations, iter/nx = %.1f, %.2f s (%.2f μs/iteration)\n",
            precond, λmax, iter, iter/ncx, t_loop, 1e6*t_loop/iter)
    # Plotting
    if show
        fig = Figure(size=(900, 750))
        ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=L"$\nabla\cdot V$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax1, xc, yc, ∇V, colormap=:inferno); Colorbar(fig[1, 2], hm)
        ax2 = Axis(fig[1, 3], aspect=DataAspect(), title=L"$P$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax2, xc, yc, Pt, colormap=:inferno); Colorbar(fig[1, 4], hm)
        ax3 = Axis(fig[2, 1], title="Convergence", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}$ error")
        lines!(ax3, Float64.(err_evo_it)./ncx, log10.(Float64.(err_evo_V)), label=L"$V$")
        lines!(ax3, Float64.(err_evo_it)./ncx, log10.(Float64.(err_evo_P)), label=L"$P$")
        axislegend(ax3)
        ax4 = Axis(fig[2, 3], aspect=DataAspect(), title=L"$\log_{10}\,\eta$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax4, xc, yc, log10.(ηc), colormap=:inferno); Colorbar(fig[2, 4], hm)
        isinteractive() && display(fig)
        save(joinpath(@__DIR__, "..", "img", "Mechanics2D_CompressibleInclusion.png"), fig, px_per_unit=2)
    end

    @show iter/ncx
    n   = length(ηc)
    @show η_h = 1.0 / sum(1.0/n ./ηc)
    @show η_g = exp( sum( 1.0/n*log.(ηc)))
    @show η_a = mean(ηc)

    return (; iter, ncx, λmax, Pt=copy(Pt), err_glob, t_loop)
end

n = 8
Stokes2D(n)
