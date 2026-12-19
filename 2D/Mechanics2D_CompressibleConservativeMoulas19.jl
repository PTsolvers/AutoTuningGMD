# 2D compressible Stokes, Moulas layer test: Powell-Hestenes + dynamic relaxation

# Initialisation
using Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))
# Macros
@views av_xa(A) =  0.5*(A[1:end-1,:].+A[2:end,:])
@views av_ya(A) =  0.5*(A[:,1:end-1].+A[:,2:end])
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) ) 
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)

# Advection term
@views function advection!(V∇X, gx, gy, X, Vx, Vy, Δx, Δy)
    gx[2:end-1,:] .= (X[2:end,:] .- X[1:end-1,:])./Δx .* Vx[2:end-1,2:end-1]
    gy[:,2:end-1] .= (X[:,2:end] .- X[:,1:end-1])./Δy .* Vy[2:end-1,2:end-1]
    V∇X           .= 0.5.*(gx[1:end-1,:] .+ gx[2:end,:] .+ gy[:,1:end-1] .+ gy[:,2:end])
end

# Momentum and continuity residuals
@views function Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
    (; Rp, ∇V, ∇ρV, V∇X, gx, gy, ρ, ρx, ρy, ρ0, Pt, Pt0, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv, K, γ_eff) = A
    (; ρref, Δt, Δx, Δy, form) = p
    # Boundaries
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    # Divergence
    ∇V    .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    # density
    ρ     .= ρref .* exp.(Pt./K)
    ρx[2:end-1,:] .= av_xa(ρ)
    ρy[:,2:end-1] .= av_ya(ρ)
    ρx[[1,end],:] .= ρ[[1,end],:]
    ρy[:,[1,end]] .= ρ[:,[1,end]]
    # mass flux
    ∇ρV .=  ( ρx[2:end,:].*Vx[2:end,2:end-1] .-ρx[1:end-1,:].*Vx[1:end-1,2:end-1])./Δx .+ (ρy[:,2:end].*Vy[2:end-1,2:end] .- ρy[:,1:end-1].*Vy[2:end-1,1:end-1])./Δy
    # Deviatoric strain rate
    Exx   .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1.0/3.0.*∇V
    Eyy   .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1.0/3.0.*∇V
    Exy   .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    # Continuity residual
    if form == 1
        advection!(V∇X, gx, gy, Pt, Vx, Vy, Δx, Δy)
        Rp    .= .-∇V .- ((Pt .- Pt0)./Δt .+ V∇X)./K
    elseif form == 2
        advection!(V∇X, gx, gy, log.(ρ), Vx, Vy, Δx, Δy)
        Rp    .= .-∇V .- ((log.(ρ) .- log.(ρ0))./Δt .+ V∇X)
    elseif form == 3
        Rp    .= (.-∇ρV .- (ρ .- ρ0)./Δt) ./ ρ
    end
    # "Deviatoric" stress
    Txx   .= 2.0.*ηc.*Exx .- γ_eff .* Rp
    Tyy   .= 2.0.*ηc.*Eyy .- γ_eff .* Rp
    Txy   .= 2.0.*ηv.*Exy 
    # Residuals
    Rx    .= (.-(Pt[2:end,:] .- Pt[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy)
    Ry    .= (.-(Pt[:,2:end] .- Pt[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx)
    return nothing
end

# DynamicRelaxationTools interface
Residual_Stokes2D_DR!(R, X, A, p) = Residual_Stokes2D!(R[1], R[2], parent(X[1]), parent(X[2]), A, p)

@views function preconditioner_and_λmax(Vx, Vy, A, p; estimator=:gershgorin, k=20)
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
@views function Stokes2D(n; form=1, geometry=:layer, verbose=false, ph_inner=:balanced, σ_inner=0.3, ardr=false, nrestart=10,
                         Δt_fact=0.1, nt=120, nout=100, λmax_estimator=:gershgorin, frames=false, extrap=2, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))

    # Continuity equation
    # form 1 - non-conservative: 1/K*DP/Dt     = -∇·V
    # form 2 - non-conservative: D(ln(ρ))/Dt   = -∇·V
    # form 3 - conservative:     ∂ρ/∂t         = -∇·(ρV)

    # Physics
    Lx, Ly   = 1.0, 1.0  # domain size
    η0       = 1.0  # matrix viscosity
    εbg      =-1.0  # background strain-rate
    ρref     = 1.0
    K0       = 1e4  # bulk modulus
    if geometry == :layer
        ηi   = 1e1  # layer viscosity
        h    = 0.3*Ly  # layer thickness
    elseif geometry == :circle
        ηi   = 1e2  # inclusion viscosity
        radi = 0.2  # inclusion radius
    end
    tM       = ηi/K0  # Maxwell time of the layer/inclusion
    Δt       = Δt_fact*tM  # physical time step

    # Numerics
    ncx, ncy = n*30, n*30  # numerical grid resolution
    ϵ        = 1e-8  # tolerance
    iterMax  = 100000  # max number of iters
    c_fact   = 0.9  # damping factor
    𝐶        = 0.99  # safety factor on the pseudo time step
    rel_drop = 1e-3  # relative drop of velocity residual per PH
    # Preprocessing
    Δx, Δy  = Lx/ncx, Ly/ncy
    
    ######################## Allocation #######################
    ρ       =  ones(ncx  ,ncy  )
    ρx      =  ones(ncx+1,ncy  )
    ρy      =  ones(ncx  ,ncy+1)
    ρ0      =  ones(ncx  ,ncy  )
    Pt      = zeros(ncx  ,ncy  )
    Pt0     = zeros(ncx  ,ncy  )
    ∇V      = zeros(ncx  ,ncy  )
    ∇ρV     = zeros(ncx  ,ncy  )
    V∇X     = zeros(ncx  ,ncy  )
    gx      = zeros(ncx+1,ncy  )
    gy      = zeros(ncx  ,ncy+1)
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
    K       = zeros(ncx  ,ncy  )
    ηc      = zeros(ncx  ,ncy  )
    ηv      = zeros(ncx+1,ncy+1)
    ηc_sharp = zeros(ncx  ,ncy  )
    ηv_sharp = zeros(ncx+1,ncy+1)
    
    ######################## Initialisation #######################
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    if geometry == :layer
        # Sharp layer
        ηc_sharp .= η0; ηc_sharp[:, abs.(yc) .< h/2] .= ηi
        ηc       .= ηc_sharp
        ηv[2:end-1,2:end-1] .= av4_harm(ηc_sharp)
    elseif geometry == :circle
        ηv_sharp .= η0; ηv_sharp[xv.^2 .+ (yv').^2 .< radi^2] .= ηi
        ηc_sharp .= η0; ηc_sharp[xc.^2 .+ (yc').^2 .< radi^2] .= ηi
        ηc    .= av4_harm(ηv_sharp)
        ηv[2:end-1,2:end-1] .= av4_harm(ηc_sharp)
    end
    # Bulk modulus
    K    .= K0
    ######################## Initial condition #######################
    Vx            .=   εbg.*xv .+    0*yce'
    Vy            .=     0*xce .- εbg.*yv'
    Vx[2:end-1,:] .= 0  # ensure non zero initial pressure residual
    Vy[:,2:end-1] .= 0  # ensure non zero initial pressure residual
    Pt            .= 0.0 
    ρ             .= ρref .* exp.(Pt./K)

    ######################## Probes #######################
    iP, jL, jM = ncx÷2, ncy÷2, 3
    time = 0.0; t_evo = Float64[]; ΔP_evo = Float64[]; Δτ_evo = Float64[]; iter_tot = 0; ph_tot = 0; ph_cap = 0
    P_evo = Matrix{Float64}[]  # pressure snapshots (frames = true)

    ####################### Numerical parameters #######################
    # Powell-Hestenes penalty
    γ_eff = ph_penalty(ηc; γ_phy=K.*Δt)
    # Fields and parameters needed by the residual function
    A = (; Rp, ∇V, ∇ρV, V∇X, gx, gy, ρ, ρx, ρy, ρ0, Pt, Pt0, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv, K, γ_eff)
    p = (; ρref, Δt, Δx, Δy, form)
    # DR parameters
    dr = DRParams(; c_fact, 𝐶, nout, ardr, nrestart)
    # FSAI preconditioner (DynamicRelaxationTools), rebuilt with the operator at each PH iteration
    XV = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]); Rw = (zero(Rx), zero(Ry))
    Mf, lw = precond === :fsai ? (FSAIPreconditioner(Rw, XV), LanczosWorkspace(Rw, XV; k=20)) : (nothing, nothing)
    ph = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    # Initial guess of each step: extrapolation of the previous solutions (extrap = 0: previous solution)
    ex = extrap > 1 ? Extrapolation((Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1], Pt); p=extrap) : nothing
    # Stopping: min(relative, RMS) residual per field (rtol = atol = ϵ); ϵ*sc.err is the error
    sc_g  = StoppingCriterion(; rtol=ϵ, measures=(:rel, :abs))  # global: (Vx, Vy, Pt), reference at the step start
    sc_dr = StoppingCriterion(; rtol=ϵ, measures=(:rel, :abs))  # DR solves: (Vx, Vy), reference: first residual

    ######################## Time loop #######################
    t_loop = @elapsed for it=1:nt
        time += Δt
        Pt0  .= Pt
        ρ0   .= ρ
        # Reference residuals: at the previous solution, independent of the initial guess
        Residual_Stokes2D!(Rx, Ry, Vx, Vy, A, p)
        set_reference!(sc_g, (Rx .+ (γ_eff[2:end,:].*Rp[2:end,:] .- γ_eff[1:end-1,:].*Rp[1:end-1,:])./Δx,
                              Ry .+ (γ_eff[:,2:end].*Rp[:,2:end] .- γ_eff[:,1:end-1].*Rp[:,1:end-1])./Δy, Rp))
        reset_reference!(sc_dr)
        # Initial guess
        ex === nothing || it == 1 || extrapolate!((Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1], Pt), ex)
        # Iteration loop
        iter = 1; err_glob = 1.0; ePt = 1.0
        reset_ardr!(dr)  # AR-DR: new ramp at each time step
        # Powell-Hestenes
        for itPH = 1:50
            if (err_glob<ϵ) break end
            ph_tot += 1
            (itPH == 50) && (ph_cap += 1)
            # Diagonal preconditioner and maximum eigenvalue
            PCx, PCy, λmax = preconditioner_and_λmax(Vx, Vy, A, p; estimator=λmax_estimator)
            if precond === :fsai     # FSAI coefficients, λmax of G A Gᵀ (Lanczos)
                fsai_preconditioner!(Mf, Residual_Stokes2D_DR!, Rw, XV, A, p; base=:zero)
                λmax = λmax_lanczos!(lw, Residual_Stokes2D_DR!, Rw, XV, A, p; M=Mf, k=20, base=:zero, bound=:ritz).λmax
            end
            # Pseudo time step is proportional to λmax
            set_λmax!(dr, λmax)
            # DR tolerance
            ph_begin!(ph, err_glob, ePt, ϵ)
            err_PT = err_glob
            itPT = 0

            # Dynamic-relaxation
            while (!ph.converged && err_glob>ϵ && itPT<=iterMax)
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
                    dr_update!(XV, (∂Vx∂τ, ∂Vy∂τ), (Rx, Ry), Mf, dr)
                end
                # Residual check
                if mod(iter, nout)==0 || iter==1
                    # Error norms
                    # DR error
                    err_PT   = ϵ*residual_error!(sc_dr, (Rx, Ry))
                    # Global error
                    err_glob = ϵ*residual_error!(sc_g, (Rx, Ry, Rp))
                    eVx, eVy, ePt = min.(sc_g.rel, sc_g.abs)
                    # Inexact PH: stop the DR solve?
                    ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), ph.balanced ? penalty_jump_norm(γ_eff.*Rp, Δx, Δy) : 0.0)
                    verbose && @printf("---> itPH = %02d iter = %06d iter/nx = %03d, err PT = %1.3e, err glob = %1.3e norm[Rx=%1.3e, Ry=%1.3e, Rp=%1.3e]\n", itPH, iter, iter/ncx, err_PT, err_glob, eVx, eVy, ePt)
                end
                iter += 1 
            end
            Pt .+= γ_eff.*Rp
        end
        iter_tot += iter
        # Final state of the step
        ρ     .= ρref .* exp.(Pt./K)
        Txx   .= 2.0.*ηc.*Exx
        push!(t_evo, time); push!(ΔP_evo, Pt[iP,jL] - Pt[iP,jM]); push!(Δτ_evo, Txx[iP,jL] - Txx[iP,jM])
        frames && push!(P_evo, copy(Pt))
        verbose && @printf("it = %03d, t/tM = %1.2e, iter/nx = %d, ΔP = %1.4e, Δτxx = %1.4e\n", it, time/tM, iter/ncx, ΔP_evo[end], Δτ_evo[end])
    end
    @printf("%s: %d iterations, %.2f s (%.2f μs/iteration)\n", precond, iter_tot, t_loop, 1e6*t_loop/iter_tot)
    @printf("form %d (%s, %s, ardr=%s): mean iter/nx per step = %.1f, mean PH iter per step = %.1f, steps hitting the PH cap = %d\n", form, geometry, ph_inner, ardr, iter_tot/nt/ncx, ph_tot/nt, ph_cap)
    @printf("    final Δτ = %.3e (λmax = %.3f), λmin = %.3e\n", dr.Δτ, dr.λmax, dr.λmin)

    return (; iter_nx=iter_tot/nt/ncx, iter_tot, t_loop, ph_cap, P_evo, t_evo, ΔP_evo, Δτ_evo, tM, Pt=copy(Pt), ∇V=copy(∇V), xc, yc, η0, ηi, εbg, K0, Ly, h = geometry==:layer ? h : NaN)
end

# Run the 3 formulations
geometry = :layer    # :layer or :circle
n        = 2
res      = [Stokes2D(n; form=f, geometry=geometry, frames=(f == 1)) for f in 1:3]

# Layer/matrix far-field total stress difference
r   = res[1]
Δσ  = -2*(r.ηi - r.η0)*r.εbg
for f in 2:3
    @printf("form 1 vs %d: max|ΔP diff|/Δσ = %1.2e, max|Δτ diff|/Δσ = %1.2e, rel. diff final P = %1.2e\n", f,
        maximum(abs.(res[f].ΔP_evo .- r.ΔP_evo))/Δσ, maximum(abs.(res[f].Δτ_evo .- r.Δτ_evo))/Δσ, norm(res[f].Pt .- r.Pt)/norm(r.Pt))
end

# Plotting
mk  = (:circle, :rect, :utriangle)
fig = Figure(size=(1000, 750))
ax1 = Axis(fig[1, 1], title=uppercasefirst(String(geometry)), ylabel=L"$\Delta\tau_{xx}/\Delta\sigma_\mathrm{ff}$")
ax2 = Axis(fig[2, 1], xlabel=L"$t/t_\mathrm{M}$", ylabel=L"$\Delta P/\Delta\sigma_\mathrm{ff}$")
if geometry == :layer
    t   = LinRange(0, r.t_evo[end], 200)
    # Infinite matrix
    e∞  = exp.(-3/4 .* t./r.tM)
    # Finite matrix with imposed top/bottom velocities
    a   = r.h/(r.Ly - r.h)
    eBC = exp.(-3/4 .* r.K0*(1+a)/(r.ηi + a*r.η0) .* t)
    lines!(ax1, t./r.tM, -(1 .- 0.5.*e∞),  color=:black, linestyle=:dash, label="Analytical (infinite matrix)")
    lines!(ax1, t./r.tM, -(1 .- 0.5.*eBC), color=:black,                  label="Analytical (kinematic BC)")
    lines!(ax2, t./r.tM,    1 .- e∞,        color=:black, linestyle=:dash, label="Analytical (infinite matrix)")
    lines!(ax2, t./r.tM,    1 .- eBC,       color=:black,                  label="Analytical (kinematic BC)")
end
for f in 1:3
    scatter!(ax1, res[f].t_evo./r.tM, res[f].Δτ_evo./Δσ, marker=mk[f], markersize=7, color=:white, strokecolor=Makie.wong_colors()[f], strokewidth=1, label="Form $(f)")
    scatter!(ax2, res[f].t_evo./r.tM, res[f].ΔP_evo./Δσ, marker=mk[f], markersize=7, color=:white, strokecolor=Makie.wong_colors()[f], strokewidth=1, label="Form $(f)")
end
axislegend(ax1, position=:rt); axislegend(ax2, position=:rb)
ax3 = Axis(fig[1, 2], aspect=DataAspect(), title=L"$P$ (form 3)", xlabel=L"$x$", ylabel=L"$y$")
hm  = heatmap!(ax3, r.xc, r.yc, res[3].Pt, colormap=:inferno); Colorbar(fig[1, 3], hm)
ax4 = Axis(fig[2, 2], aspect=DataAspect(), title=L"$P^{(3)} - P^{(1)}$", xlabel=L"$x$", ylabel=L"$y$")
hm  = heatmap!(ax4, r.xc, r.yc, res[3].Pt .- r.Pt, colormap=:balance); Colorbar(fig[2, 3], hm)
isinteractive() && display(fig)
save(joinpath(@__DIR__, "..", "img", "Mechanics2D_CompressibleConservativeMoulas19.png"), fig, px_per_unit=2)

# Animation (form 1): pressure field and layer/matrix stress differences
k   = Observable(1)
fig = Figure(size=(1000, 420))
ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=lift(i -> L"$P$, $t/t_\mathrm{M} = %$(round(r.t_evo[i]/r.tM, digits=2))$", k),
           xlabel=L"$x$", ylabel=L"$y$")
hm  = heatmap!(ax1, r.xc, r.yc, lift(i -> r.P_evo[i], k), colormap=:inferno,
               colorrange=extrema(reduce(vcat, vec.(r.P_evo)))); Colorbar(fig[1, 2], hm)
ax2 = Axis(fig[1, 3], xlabel=L"$t/t_\mathrm{M}$", ylabel="Normalised stress difference")
if geometry == :layer
    lines!(ax2, t./r.tM, 1 .- eBC,         color=:black, label=L"$\Delta P/\Delta\sigma_\mathrm{ff}$, analytical")
    lines!(ax2, t./r.tM, -(1 .- 0.5.*eBC), color=:gray,  label=L"$\Delta\tau_{xx}/\Delta\sigma_\mathrm{ff}$, analytical")
end
scatter!(ax2, lift(i -> Point2f.(r.t_evo[1:i]./r.tM, r.ΔP_evo[1:i]./Δσ), k), color=Makie.wong_colors()[1], markersize=7, label=L"$\Delta P/\Delta\sigma_\mathrm{ff}$")
scatter!(ax2, lift(i -> Point2f.(r.t_evo[1:i]./r.tM, r.Δτ_evo[1:i]./Δσ), k), color=Makie.wong_colors()[2], markersize=7, label=L"$\Delta\tau_{xx}/\Delta\sigma_\mathrm{ff}$")
axislegend(ax2, position=:rc, labelsize=12)
record(fig, joinpath(@__DIR__, "..", "img", "Mechanics2D_CompressibleConservativeMoulas19.gif"), 1:2:length(r.P_evo); framerate=12) do i
    k[] = i
end
