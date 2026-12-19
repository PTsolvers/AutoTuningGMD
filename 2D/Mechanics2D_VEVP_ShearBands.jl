# 2D visco-elasto-plastic Stokes: Powell-Hestenes + dynamic relaxation

# Initialisation
using CairoMakie, Printf, Statistics, LinearAlgebra, JLD2, DynamicRelaxationTools
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))
# Macros
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)
@views    av(A) = 0.25*(A[1:end-1,1:end-1].+A[2:end,1:end-1].+A[1:end-1,2:end].+A[2:end,2:end])
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) ) 

# Pressure on vertices
@views function vertex_pressure!(Pv, P)
    Pv[2:end-1,2:end-1] .= av(P)
    Pv[1,:] .= Pv[2,:]; Pv[end,:] .= Pv[end-1,:]
    Pv[:,1] .= Pv[:,2]; Pv[:,end] .= Pv[:,end-1]
end

@views function Residual_VEP!(Rx, Ry, Vx, Vy, A, p; frozen=false, final=false)
    (; Pt, Pt0, Pt_tr, Ptv_tr, P_num, Rp, ∇V, Exx, Eyy, Exy, Exxv, Eyyv, Exyc, EIIc, EIIv, Txx, Tyy, Txy, Txxv, Tyyv, Txyc,
       TIIc, TIIv, Txx0, Tyy0, Txy0, Txxv0, Tyyv0, Txy0c, Fc, Fv, λ̇c, λ̇v, λ̇_true_c, λ̇_true_v, ΔPψ_c, ΔPψ_v,
       ηve_c, ηve_v, ηvp_c, ηvp_v, ηvep_c, ηvep_v, ηb, γ_eff) = A
    (; Δx, Δy, G, Δt, comp, C, ϕ, ψ, K, ηvp, λ̇rel, ηrel) = p
    # Boundaries
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    # Divergence, continuity residual and PH pressure term
    ∇V    .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    Rp    .= .-∇V .- comp*(Pt.-Pt0)./ηb
    P_num .= γ_eff .* Rp
    # Deviatoric strain rate
    Exx   .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1.0/3.0.*∇V
    Eyy   .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1.0/3.0.*∇V
    Exy   .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    if !frozen
        # Yield pressure
        Pt_tr .= final ? Pt : Pt .+ P_num
        vertex_pressure!(Ptv_tr, Pt_tr)
        # Trial stresses
        Exxv[2:end-1,2:end-1] .= av(Exx)
        Eyyv[2:end-1,2:end-1] .= av(Eyy)
        Exyc  .= av(Exy)
        EIIc  .= sqrt.(0.5.*((Exx  .+ Txx0 ./(2*G*Δt)).^2 .+ (Eyy  .+ Tyy0 ./(2*G*Δt)).^2 .+ (.-(Exx  .+ Txx0 ./(2*G*Δt)).-(Eyy  .+ Tyy0 ./(2*G*Δt))).^2) .+ (Exyc .+ Txy0c./(2*G*Δt)).^2 )
        EIIv  .= sqrt.(0.5.*((Exxv .+ Txxv0./(2*G*Δt)).^2 .+ (Eyyv .+ Tyyv0./(2*G*Δt)).^2 .+ (.-(Exxv .+ Txxv0./(2*G*Δt)).-(Eyyv .+ Tyyv0./(2*G*Δt))).^2) .+ (Exy  .+ Txy0 ./(2*G*Δt)).^2 )
        Txx   .= 2.0.*ηve_c.*(Exx  .+ Txx0 ./(2*G*Δt))
        Tyy   .= 2.0.*ηve_c.*(Eyy  .+ Tyy0 ./(2*G*Δt))
        Txy   .= 2.0.*ηve_v.*(Exy  .+ Txy0 ./(2*G*Δt))
        Txxv  .= 2.0.*ηve_v.*(Exxv .+ Txxv0./(2*G*Δt))
        Tyyv  .= 2.0.*ηve_v.*(Eyyv .+ Tyyv0./(2*G*Δt))
        Txyc  .= 2.0.*ηve_c.*(Exyc .+ Txy0c./(2*G*Δt))
        TIIc  .= sqrt.(0.5.*(Txx.^2  .+ Tyy.^2  .+ (.-Txx.-Tyy).^2)   .+ Txyc.^2 )
        TIIv  .= sqrt.(0.5.*(Txxv.^2 .+ Tyyv.^2 .+ (.-Txxv.-Tyyv).^2) .+ Txy.^2 )
        # Plasticity
        Fc              .= TIIc .- C.*cosd(ϕ) .- Pt_tr .*sind(ϕ)
        Fv              .= TIIv .- C.*cosd(ϕ) .- Ptv_tr.*sind(ϕ)
        λ̇_true_c        .= 0.
        λ̇_true_v        .= 0.
        λ̇_true_c[Fc.>0] .= Fc[Fc.>0]./(ηve_c[Fc.>0] .+ ηvp .+ K.*Δt.*sind(ϕ).*sind.(ψ))
        λ̇_true_v[Fv.>0] .= Fv[Fv.>0]./(ηve_v[Fv.>0] .+ ηvp .+ K.*Δt.*sind(ϕ).*sind.(ψ))
        if final
            λ̇c .= λ̇_true_c; λ̇v .= λ̇_true_v
        else
            relax!(λ̇c, λ̇_true_c, λ̇rel); relax!(λ̇v, λ̇_true_v, λ̇rel)
        end
        ΔPψ_c           .= λ̇c.*sind(ψ).*K.*Δt
        ΔPψ_v           .= λ̇v.*sind(ψ).*K.*Δt
        ηvp_c           .= (C.*cosd(ϕ) .+ (Pt_tr  .+ ΔPψ_c).*sind(ϕ) .+ ηvp.*λ̇c) ./ (2 .* EIIc)
        ηvp_v           .= (C.*cosd(ϕ) .+ (Ptv_tr .+ ΔPψ_v).*sind(ϕ) .+ ηvp.*λ̇v) ./ (2 .* EIIv)
        # New visco-elasto-plastic viscosity (in ηvp_c, ηvp_v), relaxed or not
        ηvp_c           .= ifelse.(Fc .> 0, ηvp_c, ηve_c)
        ηvp_v           .= ifelse.(Fv .> 0, ηvp_v, ηve_v)
        if final || ηrel === nothing
            ηvep_c .= ηvp_c; ηvep_v .= ηvp_v
        else
            relax!(ηvep_c, ηvp_c, ηrel); relax!(ηvep_v, ηvp_v, ηrel)
        end
    end
    # Visco-elasto-plastic stresses
    Txx   .= 2.0.*ηvep_c.*(Exx .+ Txx0./(2*G*Δt))
    Tyy   .= 2.0.*ηvep_c.*(Eyy .+ Tyy0./(2*G*Δt))
    Txy   .= 2.0.*ηvep_v.*(Exy .+ Txy0./(2*G*Δt))
    if final
        Txxv  .= 2.0.*ηvep_v.*(Exxv .+ Txxv0./(2*G*Δt))
        Tyyv  .= 2.0.*ηvep_v.*(Eyyv .+ Tyyv0./(2*G*Δt))
        Txyc  .= 2.0.*ηvep_c.*(Exyc .+ Txy0c./(2*G*Δt))
        TIIc  .= sqrt.(0.5.*(Txx.^2  .+ Tyy.^2  .+ (.-Txx.-Tyy).^2)   .+ Txyc.^2 )
        TIIv  .= sqrt.(0.5.*(Txxv.^2 .+ Tyyv.^2 .+ (.-Txxv.-Tyyv).^2) .+ Txy.^2 )
    end
    # Residuals
    Rx    .= .-(P_num[2:end,:] .- P_num[1:end-1,:])./Δx .- (Pt[2:end,:] .- Pt[1:end-1,:])./Δx .- (ΔPψ_c[2:end,:] .- ΔPψ_c[1:end-1,:])./Δx .+ (Txx[2:end,:] .- Txx[1:end-1,:])./Δx .+ (Txy[2:end-1,2:end] .- Txy[2:end-1,1:end-1])./Δy
    Ry    .= .-(P_num[:,2:end] .- P_num[:,1:end-1])./Δy .- (Pt[:,2:end] .- Pt[:,1:end-1])./Δy .- (ΔPψ_c[:,2:end] .- ΔPψ_c[:,1:end-1])./Δy .+ (Tyy[:,2:end] .- Tyy[:,1:end-1])./Δy .+ (Txy[2:end,2:end-1] .- Txy[1:end-1,2:end-1])./Δx
    return nothing
end
# DynamicRelaxationTools interface
Residual_VEP_frozen_DR!(R, X, A, p) = Residual_VEP!(R[1], R[2], parent(X[1]), parent(X[2]), A, p; frozen=true)

function preconditioner_and_λmax!(PCx, PCy, ws, lw, X, Rw, A, p; v0=nothing, k=20, kwarm=5)
    pc = diagonal_preconditioner!(ws, Residual_VEP_frozen_DR!, Rw, X, A, p; base=:zero, period=2)
    PCx .= pc.P[1]; PCy .= pc.P[2]
    l  = v0 === nothing ?
         λmax_lanczos!(lw, Residual_VEP_frozen_DR!, Rw, X, A, p; D=pc.D, k,        base=:zero, bound=:ritz) :
         λmax_lanczos!(lw, Residual_VEP_frozen_DR!, Rw, X, A, p; D=pc.D, k=kwarm, base=:zero, bound=:sharp, v0)
    return l.λmax, l.u
end
# FSAI preconditioner (DynamicRelaxationTools) and λmax of G A Gᵀ (warm Lanczos start from the previous Ritz vector)
function fsai_preconditioner_and_λmax!(Mf, lw, X, Rw, A, p; v0=nothing, k=20, kwarm=5)
    fsai_preconditioner!(Mf, Residual_VEP_frozen_DR!, Rw, X, A, p; base=:zero)
    l = v0 === nothing ?
        λmax_lanczos!(lw, Residual_VEP_frozen_DR!, Rw, X, A, p; M=Mf, k,        base=:zero, bound=:ritz) :
        λmax_lanczos!(lw, Residual_VEP_frozen_DR!, Rw, X, A, p; M=Mf, k=kwarm, base=:zero, bound=:sharp, v0)
    return l.λmax, l.u
end

# 2D Stokes routine
@views function Stokes2D_VEP(n; nt=50, c_fact=0.5, 𝐶=0.99, nout=25, kwarm=5, ph_inner=:balanced, σ_inner=0.3, rel_drop=1e-1, rel_mode=:linear, rel_θ=1.075, ηrel_mode=:none, ηrel_θ=0.8, extrap=2, extrap_P=false, save_jld2=true, show=true, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    sc = (σ=1e6, t=1e10, L=1e3)
    # Physics
    Lx, Ly   = 2e3/sc.L, 1e3/sc.L  # domain size
    radi     = 0.1e3/sc.L  # inclusion radius
    η0       = 1e23/sc.σ/sc.t  # viscous viscosity
    ηi       = 1e10/sc.σ/sc.t  # inclusion viscosity
    G        = 3e10/sc.σ
    C        = 5e7/sc.σ
    Δt       = 4e10/sc.t
    εbg      =-1e-15*sc.t  # background strain-rate
    comp     = true                 
    K        = 5e10/sc.σ  
    ϕ        = 35.0 
    ψ        = 5.0   
    ηvp      = 2e20/sc.σ/sc.t    
    # Numerics
    ncx, ncy = 2*n*31, n*31  # numerical grid resolution
    ϵ        = 1e-6  # tolerance
    iterMax  = 20000  # max number of iters
    λ̇rel     = Relaxation(; mode=rel_mode, θ=rel_θ)  # relaxation of the plastic multiplier
    ηrel     = ηrel_mode === :none ? nothing : Relaxation(; mode=ηrel_mode, θ=ηrel_θ)  # relaxation of ηvep
    # Preprocessing
    Δx, Δy  = Lx/ncx, Ly/ncy
    # Array initialisation
    Pt       = zeros(ncx  ,ncy  )
    Pt0      = zeros(ncx  ,ncy  ) 
    Pt_tr    = zeros(ncx  ,ncy  )  # pressure after the next PH update
    Ptv_tr   = zeros(ncx+1,ncy+1)
    ΔPψ_c    = zeros(ncx  ,ncy  )
    ΔPψ_v    = zeros(ncx+1,ncy+1)
    ∇V       = zeros(ncx  ,ncy  )
    Vx       = zeros(ncx+1,ncy+2) 
    Vy       = zeros(ncx+2,ncy+1)
    EIIc     = zeros(ncx  ,ncy  )
    EIIv     = zeros(ncx+1,ncy+1)
    Exx      = zeros(ncx  ,ncy  )
    Eyy      = zeros(ncx  ,ncy  )
    Exy      = zeros(ncx+1,ncy+1)
    Exxv     = zeros(ncx+1,ncy+1)
    Eyyv     = zeros(ncx+1,ncy+1)
    Exyc     = zeros(ncx  ,ncy  )
    TIIc     = zeros(ncx  ,ncy  )
    TIIv     = zeros(ncx+1,ncy+1)
    Txx      = zeros(ncx  ,ncy  )
    Tyy      = zeros(ncx  ,ncy  )
    Txy      = zeros(ncx+1,ncy+1)
    Txxv     = zeros(ncx+1,ncy+1)
    Tyyv     = zeros(ncx+1,ncy+1)
    Txyc     = zeros(ncx  ,ncy  )
    Txx0     = zeros(ncx  ,ncy  )
    Tyy0     = zeros(ncx  ,ncy  )
    Txy0     = zeros(ncx+1,ncy+1)
    Txxv0    = zeros(ncx+1,ncy+1)
    Tyyv0    = zeros(ncx+1,ncy+1)
    Txy0c    = zeros(ncx  ,ncy  )
    Fc       = zeros(ncx  ,ncy  ) 
    Fv       = zeros(ncx+1,ncy+1) 
    λ̇c       = zeros(ncx  ,ncy  )
    λ̇v       = zeros(ncx+1,ncy+1)
    λ̇_true_c = zeros(ncx  ,ncy  )
    λ̇_true_v = zeros(ncx+1,ncy+1)
    Rx       = zeros(ncx-1,ncy  )
    Ry       = zeros(ncx  ,ncy-1)
    Rp       = zeros(ncx  ,ncy  )
    Rx0      = zeros(ncx-1,ncy  )
    Ry0      = zeros(ncx  ,ncy-1)
    ∂Vx∂τ    = zeros(ncx-1,ncy  )
    ∂Vy∂τ    = zeros(ncx  ,ncy-1)
    PCx      = zeros(ncx-1,ncy  )
    PCy      = zeros(ncx  ,ncy-1)
    ηb       = zeros(ncx  ,ncy  )
    ηc       = zeros(ncx  ,ncy  )
    ηv       = zeros(ncx+1,ncy+1)
    ηve_c    = zeros(ncx  ,ncy  )
    ηve_v    = zeros(ncx+1,ncy+1)
    ηvp_c    = zeros(ncx  ,ncy  )
    ηvp_v    = zeros(ncx+1,ncy+1)
    ηvep_c   = zeros(ncx  ,ncy  )
    ηvep_v   = zeros(ncx+1,ncy+1)
    ηc_sharp = zeros(ncx  ,ncy  )
    ηv_sharp = zeros(ncx+1,ncy+1)
    P_num    = zeros(ncx  ,ncy  )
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
    ηv[1,:] .=  ηv[2,:]; ηv[end,:] .=  ηv[end-1,:]
    ηv[:,1] .=  ηv[:,2]; ηv[:,end] .=  ηv[:,end-1]
    # Effective viscosity
    ηve_c .= (1 ./ ηc .+ 1 ./ (G*Δt)).^-1
    ηve_v .= (1 ./ ηv .+ 1 ./ (G*Δt)).^-1
    # Bulk viscosity
    ηb    .= K .* Δt
    # Powell-Hestenes penalty
    γ_eff = comp ? ph_penalty(ηve_c; γ_phy=ηb) : ph_penalty(ηve_c)
    # Fields and parameters of the residual function
    ηvep_c .= ηve_c; ηvep_v .= ηve_v
    A  = (; Pt, Pt0, Pt_tr, Ptv_tr, P_num, Rp, ∇V, Exx, Eyy, Exy, Exxv, Eyyv, Exyc, EIIc, EIIv, Txx, Tyy, Txy, Txxv, Tyyv, Txyc,
            TIIc, TIIv, Txx0, Tyy0, Txy0, Txxv0, Tyyv0, Txy0c, Fc, Fv, λ̇c, λ̇v, λ̇_true_c, λ̇_true_v, ΔPψ_c, ΔPψ_v,
            ηve_c, ηve_v, ηvp_c, ηvp_v, ηvep_c, ηvep_v, ηb, γ_eff)
    pr = (; Δx, Δy, G, Δt, comp, C, ϕ, ψ, K, ηvp, λ̇rel, ηrel)
    X  = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1])  # unknowns
    Rw = (zeros(ncx-1,ncy), zeros(ncx,ncy-1))  # work arrays
    ws = ProbeWorkspace(Rw, X; rowsums=false)
    lw = LanczosWorkspace(Rw, X; k=20)
    # Diagonal preconditioner and maximum eigenvalue
    if precond === :jacobi
        λmax, v_ritz = preconditioner_and_λmax!(PCx, PCy, ws, lw, X, Rw, A, pr)
    else
        Mf = FSAIPreconditioner(Rw, X)
        λmax, v_ritz = fsai_preconditioner_and_λmax!(Mf, lw, X, Rw, A, pr)
    end
    # Pseudo time step is proportional to λmax
    dr   = DRParams(; c_fact, 𝐶, nout)
    ph   = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(dr, λmax)
    # Initial condition: pure shear. A zero interior with pure shear on the boundaries would concentrate the initial
    # residual in the boundary cells: as reference of the relative test at the first step, it would stop it early
    Vx     .=   εbg.*xv .+    0*yce'
    Vy     .=     0*xce .- εbg.*yv'
    # Initial guess of each step: extrapolation of the previous solutions (extrap = 0: previous solution)
    # Pressure (extrap_P): no effect when γ_eff = ηb everywhere, since then Pt + γ_eff Rp = Pt0 - ηb ∇V
    # Stopping: min(relative, RMS) momentum residual (rtol = atol = ϵ; ϵ*stop.err is the error), reference at the step start
    stop = StoppingCriterion(; rtol=ϵ, measures=(:rel, :abs))
    Y  = extrap_P ? (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1], Pt) : (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1])
    ex = extrap > 1 ? Extrapolation(Y; p=extrap) : nothing
    # Time
    Tii_evo = zeros(nt) 
    it_evo  = zeros(nt)
    itg = 0
    err_evo_it, err_evo_V, err_evo_P = zeros(iterMax), zeros(iterMax), zeros(iterMax)
    if show
        o   = (; EII=Observable(zeros(ncx, ncy)), P=Observable(zeros(ncx, ncy)), title=Observable("Step 0"),
                 V=Observable(Point2f[]), Rp=Observable(Point2f[]), T=Observable(Point2f[]))
        fig = Figure(size=(900, 620))
        Label(fig[0, :], o.title, fontsize=18)
        ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=L"$\log_{10}\,\dot{\varepsilon}_{II}$ [s$^{-1}$]", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax1, xc, yc, o.EII, colormap=:inferno); Colorbar(fig[1, 2], hm)
        ax2 = Axis(fig[1, 3], aspect=DataAspect(), title=L"$P$ [Pa]", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax2, xc, yc, o.P, colormap=:inferno); Colorbar(fig[1, 4], hm)
        ax3 = Axis(fig[2, 1], title="Convergence", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}$ error")
        lines!(ax3, o.V,  label="Global error")
        lines!(ax3, o.Rp, label=L"$\Vert R_p \Vert$")
        axislegend(ax3)
        ax4 = Axis(fig[2, 3], xlabel="Time step", ylabel=L"max. $\tau_{II}$ [Pa]")
        scatterlines!(ax4, o.T, color=:black)
        colsize!(fig.layout, 1, Relative(0.43)); colsize!(fig.layout, 3, Relative(0.43))
        vs  = VideoStream(fig; framerate=6)
    end
    t_loop = @elapsed for it=1:nt
        Txx0 .= Txx; Tyy0 .= Tyy; Txy0 .= Txy; Txy0c .= Txyc;  Txxv0 .= Txxv; Tyyv0 .= Tyyv; Pt0 .= Pt
        # Reference residuals: at the previous solution, independent of the initial guess
        # (the relaxed quantities are restored: this evaluation is not an iteration)
        rlx    = copy.((λ̇c, λ̇v, ηvep_c, ηvep_v))
        Residual_VEP!(Rx, Ry, Vx, Vy, A, pr)
        set_reference!(stop, (Rx .+ (P_num[2:end,:] .- P_num[1:end-1,:])./Δx, Ry .+ (P_num[:,2:end] .- P_num[:,1:end-1])./Δy))
        foreach(copyto!, (λ̇c, λ̇v, ηvep_c, ηvep_v), rlx)
        # Initial guess
        ex === nothing || it == 1 || extrapolate!(Y, ex)
        # Iteration loop
        errPt = 1.0
        iter=0;  kiter = 0; err_glob = 1.0; err_evo_it .= 0.; err_evo_V .= 0.; err_evo_P .= 0.;
        @time for itPH = 1:1000
            # DR tolerance
            ph_begin!(ph, err_glob, err_glob, ϵ)
            err_PT = err_glob
            itPT   = 0
            while (!ph.converged && err_glob>ϵ && itPT<=iterMax)
                iter   += 1 
                itPT   += 1
                itg    += 1
                # Residuals
                Residual_VEP!(Rx, Ry, Vx, Vy, A, pr)
                if precond === :jacobi
                    # λmin update
                    update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), (PCx, PCy), iter)
                    # Damping-pong + preconditioning
                    ∂Vx∂τ  .= dr.β.*∂Vx∂τ .+ Rx./PCx  # Achtung
                    ∂Vy∂τ  .= dr.β.*∂Vy∂τ .+ Ry./PCy
                    # PT updates
                    Vx[2:end-1,2:end-1] .+= dr.α.*∂Vx∂τ
                    Vy[2:end-1,2:end-1] .+= dr.α.*∂Vy∂τ
                else
                    update_dr_parameters!(dr, (Rx, Ry), (Rx0, Ry0), (∂Vx∂τ, ∂Vy∂τ), Mf, iter)
                    dr_update!(X, (∂Vx∂τ, ∂Vy∂τ), (Rx, Ry), Mf, dr)
                end
                # Residual check
                if itPT==1 || mod(iter, nout)==0
                    errPt = norm(Rp)
                    # Global error: momentum residuals and plastic multiplier
                    nλ̇       = norm(λ̇_true_c) + norm(λ̇_true_v)
                    eλ̇       = nλ̇ > 0 ? (norm(λ̇c .- λ̇_true_c) + norm(λ̇v .- λ̇_true_v))/nλ̇ : 0.0
                    err_glob = max(ϵ*residual_error!(stop, (Rx, Ry)), eλ̇)
                    err_PT   = err_glob
                    # Inexact PH: stop the DR solve?
                    ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), ph.balanced ? penalty_jump_norm(P_num, Δx, Δy) : 0.0)
                    kiter += 1
                    err_evo_V[kiter] = err_glob; err_evo_P[kiter] = errPt; err_evo_it[kiter] = iter
                end
                if mod(iter, nout)==0
                    # Preconditioner and λmax
                    if precond === :jacobi
                        λmax, v_ritz = preconditioner_and_λmax!(PCx, PCy, ws, lw, X, Rw, A, pr; v0=v_ritz, kwarm)
                    else
                        λmax, v_ritz = fsai_preconditioner_and_λmax!(Mf, lw, X, Rw, A, pr; v0=v_ritz, kwarm)
                    end
                    set_λmax!(dr, λmax)
                end
            end
            @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e, ||Rp|| = %1.3e, max(F) = %1.2e\n", itPH, iter, iter/ncx, err_glob, errPt, max(maximum(Fc), maximum(Fv)))
            # Pressure update
            Pt .+= γ_eff.*Rp
            invalidate!(dr)
            if (err_glob<ϵ) break end
        end
        # Final state of the step
        Residual_VEP!(Rx, Ry, Vx, Vy, A, pr; final=true)
        # Plastic pressure correction
        Pt .+= ΔPψ_c 
        # Keep track of stuff
        Tii_evo[it] = maximum(TIIc)
        it_evo[it]  = iter/ncx
        @show err_evo_it[1:kiter]
        @show err_evo_V[1:kiter]
        # Plotting
        EIIc  .= sqrt.(0.5.*((Exx).^2 .+ (Eyy).^2 .+ (.-(Exx).-(Eyy)).^2) .+ (Exyc).^2 )
        if show
            o.title[] = "Step $it"
            o.EII[]   = log10.(EIIc./sc.t)
            o.P[]     = Pt.*sc.σ
            o.V[]     = Point2f.(err_evo_it[1:kiter]./ncx, log10.(err_evo_V[1:kiter]))
            o.Rp[]    = Point2f.(err_evo_it[1:kiter]./ncx, log10.(err_evo_P[1:kiter]))
            o.T[]     = Point2f.(1:it, Tii_evo[1:it].*sc.σ)
            autolimits!(ax3); autolimits!(ax4)
            (it == 1 || mod(it, 2) == 0) && recordframe!(vs)
        end
        @show iter/ncx
        @show itg

        filename = @sprintf("VEP%03d.jld2", it)
        save_jld2 && JLD2.save(filename, "err_evo_it", err_evo_it, "ncx", ncx, "kiter", kiter, "err_evo_V", err_evo_V, "err_evo_P", err_evo_P, "it_evo", it_evo, "Tii_evo", Tii_evo,  "xc", xc, "yc", yc, "∇V", ∇V, "EIIc", EIIc, "Pt", Pt )

    end
    if show
        isinteractive() && display(fig)
        CairoMakie.save(joinpath(@__DIR__, "..", "img", "Mechanics2D_VEVP_ShearBands.gif"), vs)
    end
    n   = length(ηc)
    @show η_h = 1.0 / sum(1.0/n ./ηc)
    @show η_g = exp( sum( 1.0/n*log.(ηc)))
    @show η_a = mean(ηc)
    @printf("%s: %d iterations, %.2f s (%.2f μs/iteration)\n", precond, itg, t_loop, 1e6*t_loop/itg)
    return (; itg, ncx, it_evo, Tii_evo, Pt=copy(Pt), t_loop)
end

Stokes2D_VEP(4)
