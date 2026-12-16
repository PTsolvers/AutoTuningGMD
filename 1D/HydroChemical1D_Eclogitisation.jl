# 1D hydro-chemical model of eclogitisation

using CairoMakie, LinearAlgebra, Printf, MAT, DynamicRelaxationTools
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Linear interpolation in the regular look-up table
@views function Itp1D_scalar1(xlt, varlt, xdata, dx, xmin)
    r  = (xdata - xmin) / dx
    isfinite(r) || return oftype(float(xdata), NaN)  # diverged iterate
    iW = Int(clamp(floor(r) + 1, 1, size(xlt,1)-2))
    wW = 1. - (xdata - xlt[iW]) / dx
    return wW * varlt[iW] + (1. - wW) * varlt[iW + 1]
end
# Reverse look-up
function _interval(xlt, xdata)
    i = searchsortedlast(xlt, xdata)
    return clamp(i, 1, length(xlt)-1)
end
function Itp1D_rev_scalar1(xlt, varlt, xdata)
    i = _interval(xlt, xdata)
    w = (xlt[i+1] - xdata) / (xlt[i+1] - xlt[i])
    return w * varlt[i] + (1. - w) * varlt[i+1]
end
function Itp1D_rev_slope1(xlt, varlt, xdata)
    i = _interval(xlt, xdata)
    return (varlt[i+1] - varlt[i]) / (xlt[i+1] - xlt[i])
end
# Largest slope in a window
function Itp1D_rev_maxslope1(xlt, varlt, xdata, δ)
    i1, i2 = _interval(xlt, xdata - δ), _interval(xlt, xdata + δ)
    return maximum(k -> (varlt[k+1] - varlt[k]) / (xlt[k+1] - xlt[k]), i1:i2)
end

function LoadData()
    # Read Lookup tables
    file      = matopen( string(@__DIR__, "/LUT_plagio_eclo.mat") )
    Pf_lt     = Array(read(file, "Pf_lt"))[:]
    ρg_lt     = Array(read(file, "rho_g"))[:]
    ρe_lt     = Array(read(file, "rho_e"))[:]
    ρw_lt     = Array(read(file, "rho_w"))[:]
    close(file)
    n_lu      = length(Pf_lt)
    ρs_lt = zeros(n_lu)
    ρf_lt = zeros(n_lu)
    # Infos from LT
    ΔP_lt      = Pf_lt[2] - Pf_lt[1]
    ieclo_in   = findfirst(xc-> xc > 0.0 ,ρe_lt)  # first nodes of Pf_lt in eclogite
    Pf_eclo_in = Pf_lt[ieclo_in]  # corresponding Pf value
    Pf_gr_out  = Pf_lt[ieclo_in-1]  # previous Pf value
    # DENSITIES and COMPRESSIBILITY
    ρs_lt .= ρg_lt
    ρs_lt[Pf_lt .>= Pf_eclo_in] .= ρe_lt[Pf_lt .>= Pf_eclo_in]
    # ρfluid = ρwater
    ρf_lt .= ρw_lt
    # get β
    βf_lt = diff(log.(ρf_lt), dims=1) ./ diff(Pf_lt, dims=1)
    return Pf_lt, ΔP_lt, βf_lt, ρf_lt, ρs_lt, ρg_lt, Pf_gr_out
end

# Boundary conditions
function set_bc!(ρT, t, p)
    ρT[1]   = t < p.t_pert ?  2*p.ρTWest-ρT[2] : ρT[2]
    ρT[end] = ρT[end-1]
end

# Pf(ρT) and properties
function properties!(M, ρT, p, LU)
    (; Pf, ρf, ϕ) = M
    for i in eachindex(ρT)
        Pf[i] = Itp1D_rev_scalar1(LU.ρT_lt, LU.Pf_lt, ρT[i])
        ρs    = Itp1D_scalar1(LU.Pf_lt, LU.ρs_lt, Pf[i], LU.ΔP_lt, LU.Pf_lt[1])
        ρf[i] = Itp1D_scalar1(LU.Pf_lt, LU.ρf_lt, Pf[i], LU.ΔP_lt, LU.Pf_lt[1])
        Xs    = p.Xs_g - (p.Xs_g - p.Xs_e) * (Pf[i] > p.Pf_gr_out)
        ϕ[i]  = max(1.0 - p.ρs_tot / ρs / Xs, 0.0)  # no negative porosity
    end
end

# Face transmissivities ρf k(ϕ)
function transmissivity!(Cv, M, p)
    (; ρf, ϕ) = M
    for i in eachindex(Cv)
        Cv[i] = 0.5*(ρf[i] + ρf[i+1]) * p.k_ηf0 * (0.5*(ϕ[i] + ϕ[i+1]))^p.npow
    end
end

# Mass conservation residual
function Residual_HC!(R, ρT, M, p, LU, s)
    (; Pf, ρT0, 𝐷) = M
    set_bc!(ρT, s.t, p)
    properties!(M, ρT, p, LU)
    transmissivity!(𝐷, M, p)
    for i in eachindex(R)
        qW   = -𝐷[i]   * (Pf[i+1] - Pf[i]  ) / s.Δx
        qE   = -𝐷[i+1] * (Pf[i+2] - Pf[i+1]) / s.Δx
        R[i] = -(ρT[i+1] - ρT0[i+1]) / s.Δt - (qE - qW) / s.Δx
    end
end

# Symmetrised linearisation
function Residual_HC_sym!(R, y, M, p, LU, s)
    (; Cv_lin, sqS) = M
    n = length(R)
    for i in 1:n
        z  = sqS[i+1]*y[i+1]
        # Dirichlet ghost
        zW = i > 1 ? sqS[i]*y[i]     : (s.t < p.t_pert ? (sqS[2] > 0 ? -sqS[1]^2/sqS[2]*y[2] : 0.0) : z)
        zE = i < n ? sqS[i+2]*y[i+2] : z
        R[i] = -y[i+1]/s.Δt + sqS[i+1] * (Cv_lin[i+1]*(zE - z) - Cv_lin[i]*(z - zW)) / s.Δx^2
    end
end
# DynamicRelaxationTools interface
Residual_HC_sym_DR!(R, x, args...) = Residual_HC_sym!(R, parent(x), args...)

# Linearise, then P and λmax
function preconditioner_and_λmax!(PC, ws, lw, yw, Rw, ρT, M, p, LU, s; v0=nothing, k=20, kwarm=5)
    set_bc!(ρT, s.t, p)
    properties!(M, ρT, p, LU)
    transmissivity!(M.Cv_lin, M, p)
    for i in eachindex(ρT)
        M.sqS[i] = sqrt(max(Itp1D_rev_maxslope1(LU.ρT_lt, LU.Pf_lt, ρT[i], s.δρ), 0.0))
    end
    pc = diagonal_preconditioner!(ws, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; base=:zero)
    PC .= pc.P
    l  = v0 === nothing ?
         λmax_lanczos!(lw, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; D=pc.D, k,        base=:zero, bound=:ritz) :
         λmax_lanczos!(lw, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; D=pc.D, k=kwarm, base=:zero, bound=:sharp, v0)
    return l.λmax, l.u
end
# FSAI preconditioner (DynamicRelaxationTools) of the symmetrised linearisation and λmax of G A Gᵀ
function fsai_preconditioner_and_λmax!(Mf, lw, yw, Rw, ρT, M, p, LU, s; v0=nothing, k=20, kwarm=5)
    set_bc!(ρT, s.t, p)
    properties!(M, ρT, p, LU)
    transmissivity!(M.Cv_lin, M, p)
    for i in eachindex(ρT)
        M.sqS[i] = sqrt(max(Itp1D_rev_maxslope1(LU.ρT_lt, LU.Pf_lt, ρT[i], s.δρ), 0.0))
    end
    fsai_preconditioner!(Mf, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; base=:zero)
    l = v0 === nothing ?
        λmax_lanczos!(lw, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; M=Mf, k,        base=:zero, bound=:ritz) :
        λmax_lanczos!(lw, Residual_HC_sym_DR!, Rw, yw, M, p, LU, s; M=Mf, k=kwarm, base=:zero, bound=:sharp, v0)
    return l.λmax, l.u
end

# Look-up table
function plot_lut(Pf_lt, ρs_tot, ρs_lt, ρf_lt, ρT_lt)
    fig = Figure(size=(600, 400))
    ax  = Axis(fig[1, 1], xlabel=L"$P_f$ [GPa]", ylabel=L"$\rho$ [kg m$^{-3}$]", title="Look-up table")
    lines!(ax, Pf_lt./1e9, ρs_tot.*ones(size(Pf_lt)), color=:orange, linestyle=:dash, linewidth=2, label=L"$\rho_s^\mathrm{tot}$")
    lines!(ax, Pf_lt./1e9, ρs_lt, color=:cyan,  linewidth=2, label=L"$\rho_s$")
    lines!(ax, Pf_lt./1e9, ρf_lt, color=:red,   linewidth=2, label=L"$\rho_f$")
    lines!(ax, Pf_lt./1e9, ρT_lt, color=:black, linestyle=:dash, linewidth=2, label=L"$\rho_T$")
    axislegend(ax, position=:rc)
    isinteractive() && display(fig)
end

# Animation of the state: figure built once, one frame per call of state_frame!
function state_movie(xc, Pfi, M, ρT, Pf_gr_out, ncx)
    o   = (; title=Observable{Any}(L"$t = 0$ days"), Pf=Observable(M.Pf./1e9), ρT=Observable(copy(ρT)),
             ϕ=Observable(copy(M.ϕ)), it=Observable(Point2f[]))
    fig = Figure(size=(900, 650))
    ax1 = Axis(fig[1, 1], xlabel=L"$x$ [m]", ylabel=L"$P_f$ [GPa]", title=o.title)
    lines!(ax1, xc, Pfi./1e9, color=:black, linewidth=1, label=L"$P_f^\mathrm{ini}$")
    hlines!(ax1, Pf_gr_out/1e9, color=:green, linestyle=:dash, linewidth=2, label=L"$P_r$")
    scatterlines!(ax1, xc, o.Pf, color=:red, markersize=4, label=L"$P_f$")
    axislegend(ax1, position=:rt)
    ax2 = Axis(fig[1, 2], xlabel=L"$x$ [m]", ylabel=L"$\rho_T$ [kg m$^{-3}$]")
    scatterlines!(ax2, xc, o.ρT, color=:black, markersize=4)
    ax3 = Axis(fig[2, 1], xlabel=L"$x$ [m]", ylabel=L"$\phi$")
    scatterlines!(ax3, xc, o.ϕ, color=:blue, markersize=4)
    ax4 = Axis(fig[2, 2], xlabel="Time step", ylabel=L"DR iterations / $n_x$")
    scatterlines!(ax4, o.it, color=:black, markersize=6)
    return (; fig, o, axes=(ax1, ax2, ax3, ax4), vs=VideoStream(fig; framerate=8), ncx)
end

function state_frame!(mv, M, ρT, t, it_evo)
    tday = @sprintf("%.3f", t/24/3600)
    mv.o.title[] = L"$t = %$(tday)$ days"
    mv.o.Pf[] = M.Pf./1e9; mv.o.ρT[] = copy(ρT); mv.o.ϕ[] = copy(M.ϕ)
    mv.o.it[] = Point2f.(1:length(it_evo), it_evo./mv.ncx)
    foreach(autolimits!, mv.axes)
    recordframe!(mv.vs)
    return nothing
end

function main_HC(; nt=100, ncx=101, 𝐶=0.99, c_fact=0.9, nout=10, nprobe=nout, δρ=50.0, ardr=false, nrestart=10, kwarm=5, ϵ=1e-8,
                   niter=50_000, verbose=false, show=true, nplot=2, extrap=2, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))

    # Physical parameters
    Lx        = 0.05  # model length [m]
    Pbg       = 15.0e8  # background pressure
    Pamp      = 1.0e9  # Pressure perturbation
    wini      = 0.005  # Initial perturbation width
    t_pert    = 0.3*24*3600  # t of the fluid pulse
    k_ηf0     = 1e-19/1e-3  # k/ηf
    npow      = 3
    Xs_g      = 1.0  # Prop. of the solid phase in granulite
    Xs_e      = 0.993  # Prop. of the solid phase in eclogite

    # Model numerics
    CFL_t    = 0.09  # explicit time step limit, times dt_fact
    dt_fact  = 100
    # preprocessing
    Δx       = Lx/ncx  # grid spacing
    xc       = LinRange(-Δx/2, Lx+Δx/2, ncx+2)  # grid points coordinates
    # Read Lookup tables
    Pf_lt, ΔP_lt, βf_lt, ρf_lt, ρs_lt, ρg_lt, Pf_gr_out = LoadData()
    # Total solid mass
    ρs_tot = Itp1D_scalar1( Pf_lt, ρg_lt, Pbg, ΔP_lt, Pf_lt[1])
    # Proportion of the solid phase
    Xs_lt  = Xs_g .- (Xs_g .- Xs_e) .* (Pf_lt .> Pf_gr_out)
    ϕ_lt   = 1.0 .- ρs_tot ./ ρs_lt ./ Xs_lt
    ρT_lt  = (1.0 .- ϕ_lt) .* ρs_lt .+ ϕ_lt .* ρf_lt
    issorted(ρT_lt) || error("ρT(Pf) must be monotone for the reverse look-up")
    show && plot_lut(Pf_lt, ρs_tot, ρs_lt, ρf_lt, ρT_lt)
    LU = (; ρT_lt, Pf_lt, ΔP_lt, ρs_lt, ρf_lt)
    # Allocate centroid arrays
    ρT      = zeros(ncx+2)
    M  = (; Pf=zeros(ncx+2), ρT0=zeros(ncx+2), ρf=zeros(ncx+2), ϕ=zeros(ncx+2), sqS=zeros(ncx+2),
            𝐷=zeros(ncx+1), Cv_lin=zeros(ncx+1))
    R       = zeros(ncx)
    R0      = zeros(ncx)
    ∂ρT∂τ   = zeros(ncx)
    PC      = ones(ncx)
    # Initialise
    Pfi     = fill(Pbg, ncx+2)  # Background pressure without fluid pressure
    Pfi[xc .<= wini] .+= Pamp
    ρT     .= [Itp1D_scalar1(Pf_lt, ρT_lt, P, ΔP_lt, Pf_lt[1]) for P in Pfi]

    p  = (; Pf_gr_out, ρTWest=ρT[1], npow, k_ηf0, t_pert, Xs_g, Xs_e, ρs_tot)

    # DynamicRelaxationTools workspaces
    x  = view(ρT, 2:ncx+1)
    yw = view(zeros(ncx+2), 2:ncx+1)
    Rw = zeros(ncx)
    ws = ProbeWorkspace(Rw, yw; rowsums=false)
    lw = LanczosWorkspace(Rw, yw; k=20)
    Mf = precond === :fsai ? FSAIPreconditioner(Rw, yw) : nothing
    dr = DRParams(; c_fact, 𝐶, nout, ardr, nrestart)
    ex = extrap > 1 ? Extrapolation(x; p=extrap) : nothing  # initial guess of each step (extrap = 0: previous solution)
    sc = StoppingCriterion(; rtol=ϵ, measures=:rel)  # ‖R‖/‖R⁰‖, reference: residual at the previous solution

    t = 0.0; iter_tot = 0; it_evo = Int[]; diverged = false
    mv = show ? state_movie(xc, Pfi, M, ρT, Pf_gr_out, ncx) : nothing
    # Time loop
    for it = 1:nt
        # Old values
        set_bc!(ρT, t, p)
        properties!(M, ρT, p, LU)
        M.ρT0 .= ρT
        # Time step
        transmissivity!(M.𝐷, M, p)
        βf    = [Itp1D_scalar1(Pf_lt, βf_lt, P, ΔP_lt, Pf_lt[1]) for P in M.Pf]
        Dcmax = maximum(max.(M.𝐷[1:end-1], M.𝐷[2:end]) ./ M.ρf[2:end-1] ./ βf[2:end-1])
        Δt    = dt_fact*CFL_t*Δx^2*minimum(M.ρf)/maximum(ρT)/Dcmax
        s     = (; t, Δt, Δx, δρ)
        # Reference residual: at the previous solution, independent of the initial guess
        Residual_HC!(R, ρT, M, p, LU, s); set_reference!(sc, R)
        # Initial guess: extrapolation of the previous solutions
        q = ex === nothing ? 1 : extrapolate!(x, ex; Δt)
        iter = 0
        for attempt = 1:2  # second attempt: from the previous solution
            # Preconditioner and λmax
            if precond === :jacobi
                λmax, v_ritz = preconditioner_and_λmax!(PC, ws, lw, yw, Rw, ρT, M, p, LU, s)
            else
                λmax, v_ritz = fsai_preconditioner_and_λmax!(Mf, lw, yw, Rw, ρT, M, p, LU, s)
            end
            set_λmax!(dr, λmax); reset_ardr!(dr)
            # Pseudo transient loop
            for outer iter = 1:niter
                # Residual
                Residual_HC!(R, ρT, M, p, LU, s)
                if precond === :jacobi
                    # λmin or AR-DR coefficients
                    update_dr_parameters!(dr, R, R0, ∂ρT∂τ, PC, iter)
                    # Pseudo-rate and density updates
                    ∂ρT∂τ .= dr.β .* ∂ρT∂τ .+ R ./ PC
                    x     .+= dr.α .* ∂ρT∂τ
                else
                    update_dr_parameters!(dr, R, R0, ∂ρT∂τ, Mf, iter)
                    dr_update!(x, ∂ρT∂τ, R, Mf, dr)
                end
                if iter==1 || mod(iter, nout) == 0
                    residual_error!(sc, R)
                    verbose && @printf("Step %04d --- Iteration %06d: ||R||/||R0|| = %1.3e, λmax = %.4f, λmin = %.3e\n", it, iter, sc.rel[1], dr.λmax, dr.λmin)
                    (!isfinite(sc.err) || sc.rel[1] > 1e10) && (diverged = true; break)
                    sc.converged && break
                end
                if mod(iter, nprobe) == 0
                    # Nonlinear problem
                    ok = try
                        if precond === :jacobi
                            λmax, v_ritz = preconditioner_and_λmax!(PC, ws, lw, yw, Rw, ρT, M, p, LU, s; v0=v_ritz, kwarm)
                        else
                            λmax, v_ritz = fsai_preconditioner_and_λmax!(Mf, lw, yw, Rw, ρT, M, p, LU, s; v0=v_ritz, kwarm)
                        end
                        true
                    catch e
                        e isa ArgumentError || rethrow(e)
                        false
                    end
                    ok || (diverged = true; break)
                    set_λmax!(dr, λmax)
                end
            end
            iter == niter && (diverged = true)  # no convergence within niter iterations
            # Failed solve from the extrapolated guess: retry from the previous solution
            (diverged && q > 1 && restore_previous!(x, ex)) || break
            verbose && @printf("Step %04d: retry from the previous solution\n", it)
            iter_tot += iter; diverged = false; q = 1; ∂ρT∂τ .= 0.0
            precond === :fsai && reset_momentum!(Mf)
        end
        iter_tot += iter; push!(it_evo, iter)
        diverged && (verbose && @printf("diverged at step %d\n", it); break)
        t += Δt
        # Visualisation
        show && (it == 1 || mod(it, nplot) == 0 || it == nt) && state_frame!(mv, M, ρT, t, it_evo)
    end
    if show
        isinteractive() && display(mv.fig)
        save(joinpath(@__DIR__, "..", "img", "HydroChemical1D_Eclogitisation.gif"), mv.vs)
    end
    return (; iter_tot, it_evo, diverged, Pf=copy(M.Pf), ρT=copy(ρT), t, ncx)
end

r = main_HC()
@printf("%d steps, %d DR iterations (%.1f iter/nx per step)\n", length(r.it_evo), r.iter_tot, r.iter_tot/length(r.it_evo)/r.ncx)
