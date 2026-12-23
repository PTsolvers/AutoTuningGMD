# 1D power-law Poisson: inexact Newton with dynamic relaxation (DR) as the inner linear solver
#   0 = (k(∂u/∂x) ∂u/∂x)' - b,   k = k_ref (|∂u/∂x|² + ε²)^((1/n-1)/2) + k_ref,   Dirichlet u(-L/2), u(L/2)
#   - Newton step: J Δu = -F(u), no tangent operator coded: the products J v come from the nonlinear residual itself,
#       jvp = :ad  forward-mode AD (ForwardDiff dual numbers u + ε v through the residual): exact, linear in v
#       jvp = :fd  directional finite difference (F(u + h v) - F(u))/h: no dependency, but inaccurate where the
#                  residual varies on scales below the perturbation (n = 3: k(g) varies on the scale ε = 1e-6 of g)
#     For this problem J is a diffusion operator with the tangent coefficient k + g ∂k/∂g > 0 (g = ∂u/∂x):
#     symmetric positive definite, as DR requires
#   - inner solve: matrix-free DR on the linearised residual R(Δu) = F + J Δu, Jacobi preconditioner and λmax
#     probed through the same products once per Newton step (DynamicRelaxationTools); λ-based damping with λmin
#     carried over between steps, or AR-DR (ardr = true; needed with :fd, whose noise corrupts the λmin estimate)
#   - inexact Newton: the inner solve stops at ‖R‖ ≤ η ‖F‖ (Eisenstat-Walker forcing term η)
#   - globalisation: backtracking line search on ‖F‖
#   - GPU friendly: residual evaluations, the DR update and a few reductions; no assembled matrix

using CairoMakie, LinearAlgebra, MathTeXEngine, Printf, DynamicRelaxationTools, ForwardDiff
Makie.update_theme!( fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Nonlinear residual F(u) = (k u')' - b (ghost cells: Dirichlet); also sets the flux coefficient k and ∂u∂x
@views function Residual!(F, u, k, ∂u∂x, k_ref, b, uBC, Δx, n; ε=1e-6)
    u[1]   = 2*uBC.W - u[2]
    u[end] = 2*uBC.E - u[end-1]
    ∂u∂x  .= (u[2:end] .- u[1:end-1]) ./ Δx
    k     .= k_ref .* (∂u∂x.^2 .+ ε^2).^((1/n-1)/2) .+ k_ref
    F     .= (k[2:end].*∂u∂x[2:end] .- k[1:end-1].*∂u∂x[1:end-1]) ./ Δx .- b
    return nothing
end

# Linearised residual R(v) = F(u) + J v: one residual evaluation, in the work arrays W (dual numbers for AD).
# The boundary values are imposed on u + ε v, so v has homogeneous boundary conditions
struct JVP end   # ForwardDiff tag
@views function Residual_lin!(R, v, u, F, W, args...)
    if eltype(W.u) <: ForwardDiff.Dual       # AD: J v = ε-part of F(u + ε v)
        W.u[1] = W.u[end] = zero(eltype(W.u))
        W.u[2:end-1] .= ForwardDiff.Dual{JVP}.(u[2:end-1], v)
        Residual!(W.F, W.u, W.k, W.∂u∂x, args...)
        R .= F .+ ForwardDiff.partials.(W.F, 1)
    else                                      # FD: J v = (F(u + h v) - F(u))/h
        nv = norm(v)
        nv == 0 && (R .= F; return nothing)
        h  = sqrt(eps(eltype(u)))*(1 + norm(u))/nv
        W.u .= u; W.u[2:end-1] .+= h .* v
        Residual!(W.F, W.u, W.k, W.∂u∂x, args...)
        R  .= F .+ (W.F .- F) ./ h
    end
    return nothing
end

# Eisenstat-Walker forcing term (choice 2, with safeguard), not below what the final tolerance needs
function forcing(η, nF, nF_old, nF_min; γ=0.9, α=2.0, ηmax=0.5)
    ηn = γ*(nF/nF_old)^α
    γ*η^α > 0.1 && (ηn = max(ηn, γ*η^α))
    return clamp(ηn, 0.5*nF_min/nF, ηmax)
end

function newton_dr(; n, ncx=800, tol=1e-8, jvp=:ad, 𝐶=0.9, c_fact=0.9, nout=10, ηmax=0.5, ardr=false, itmax_out=100,
                   itmax_in=10^6, verbose=true)
    # Domain, coefficient, boundary conditions
    L     = 1.0
    Δx    = L/ncx
    xc    = LinRange(-L/2+Δx/2, L/2-Δx/2, ncx)
    xv    = LinRange(-L/2, L/2, ncx+1)
    uBC   = (W=1.0, E=2.0)
    b     = zeros(ncx)
    k_ref = @. 1 + 100 * ( (1 + exp(-200 * (xv + 0.1)))^(-1)  - (1 + exp(-200 * (xv - 0.1)))^(-1) )
    # Allocations
    u, un     = zeros(ncx+2), zeros(ncx+2)
    k, ∂u∂x   = zeros(ncx+1), zeros(ncx+1)
    F, Fn, R, R0, Δu, ∂Δu∂τ = (zeros(ncx) for _ in 1:6)
    jvp in (:ad, :fd) || throw(ArgumentError("jvp: :ad or :fd"))
    Tw    = jvp === :ad ? ForwardDiff.Dual{JVP, Float64, 1} : Float64
    W     = (; u=zeros(Tw, ncx+2), F=zeros(Tw, ncx), k=zeros(Tw, ncx+1), ∂u∂x=zeros(Tw, ncx+1))  # work arrays of J v
    args  = (k_ref, b, uBC, Δx, n)
    ws    = ProbeWorkspace(R, Δu)
    # Initial guess: linear profile between the boundary values (a zero guess concentrates a huge residual in the
    # boundary cells, which makes any relative tolerance meaningless for n < 1)
    u    .= uBC.W .+ (uBC.E - uBC.W) .* (LinRange(-L/2-Δx/2, L/2+Δx/2, ncx+2) .+ L/2) ./ L
    Residual!(F, u, k, ∂u∂x, k_ref, b, uBC, Δx, n)
    # Stopping: outer ‖F‖/‖F⁰‖, inner ‖R‖ ≤ η ‖F‖ (reference set at each Newton step)
    sc    = StoppingCriterion(; rtol=tol, measures=:rel)
    sc_in = StoppingCriterion(; rtol=ηmax, measures=:rel)
    residual_error!(sc, F)
    nF, nF0 = norm(F), norm(F)
    nF_old, η, λmin = nF, ηmax, 0.0
    nFev, iter_in, iout = 1, 0, 0
    hist  = (it=[0], err=[1.0])
    while !sc.converged && iout < itmax_out
        iout += 1
        # Jacobi preconditioner and λmax of J (Gershgorin bound, sharp for diffusion), probed by finite differences
        g     = λmax_gershgorin!(ws, Residual_lin!, R, Δu, u, F, W, args...; base=:zero)
        P     = g.D .* g.s
        nFev += g.nres
        # Forcing term
        iout > 1 && (η = forcing(η, nF, nF_old, tol*nF0; ηmax))
        sc_in.rtol = η; set_reference!(sc_in, nF)
        # Inner DR solve of J Δu = -F, from Δu = 0; damping from the λmin of the previous Newton step
        dr = DRParams(; c_fact, 𝐶, nout, ardr)
        set_λmax!(dr, g.λmax); ardr || set_λmin!(dr, λmin)
        Δu .= 0.0; ∂Δu∂τ .= 0.0
        it  = 0
        while it < itmax_in
            it += 1
            Residual_lin!(R, Δu, u, F, W, args...)
            update_dr_parameters!(dr, R, R0, ∂Δu∂τ, P, it)
            ∂Δu∂τ .= dr.β .* ∂Δu∂τ .+ R ./ P
            Δu   .+= dr.α .* ∂Δu∂τ
            mod(it, nout) == 0 && (residual_error!(sc_in, R); sc_in.converged) && break
        end
        iter_in += it; nFev += it
        ardr || (λmin = dr.λmin)
        # Backtracking line search on ‖F‖ (Armijo)
        nF_old = nF
        λ = 1.0
        for ls = 1:30
            un .= u; un[2:end-1] .+= λ .* Δu
            Residual!(Fn, un, k, ∂u∂x, k_ref, b, uBC, Δx, n); nFev += 1
            nFn = norm(Fn)
            (isfinite(nFn) && nFn <= (1 - 1e-4*λ)*nF || ls == 30) && (nF = nFn; break)
            λ /= 2
        end
        u .= un; F .= Fn
        residual_error!(sc, F)
        push!(hist.it, iter_in); push!(hist.err, sc.rel[1])
        verbose && @printf("  Newton %3d: ‖F‖/‖F⁰‖ = %.3e, η = %.2e, step = %.3f, DR iterations = %5d (λmax = %.3f, λmin = %.2e)\n",
                           iout, sc.rel[1], η, λ, it, dr.λmax, dr.λmin)
        isfinite(nF) || break
    end
    @printf("%s, n = %4.2f: %s in %d Newton steps, %d DR iterations (%.1f per nx), %d residual evaluations\n",
            jvp, n, sc.converged ? "converged" : "NOT converged", iout, iter_in, iter_in/ncx, nFev)
    return (; xc, xv, u=u[2:end-1], k=copy(k), k_ref, iout, iter_in, nFev, hist, ncx, converged=sc.converged)
end

# -------------------------------------------------------#

let
    ns   = (0.3, 0.5, 0.9, 1.5, 3.0)
    sols = [newton_dr(; n, ncx=800, tol=1e-8) for n in ns]
    # Figure
    fig = Figure(size=(1100, 380), fontsize=16)
    ax1 = Axis(fig[1, 1], title=L"$$(a) Solution", xlabel=L"$x$", ylabel=L"$u$")
    ax2 = Axis(fig[1, 2], title=L"$$(b) Coefficient", xlabel=L"$x$", ylabel=L"$\log_{10}\, k$")
    ax3 = Axis(fig[1, 3], title=L"$$(c) Convergence", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}\, \Vert F \Vert / \Vert F^0 \Vert$")
    for (n, s) in zip(ns, sols)
        lines!(ax1, s.xc, s.u, label=L"$n = %$(n)$")
        lines!(ax2, s.xv, log10.(s.k))
        scatterlines!(ax3, s.hist.it ./ s.ncx, log10.(s.hist.err), markersize=6)
    end
    axislegend(ax1, position=:lt)
    isinteractive() && display(fig)
    save(joinpath(@__DIR__, "..", "img", "Poisson1D_NonLinear_NewtonDR.png"), fig, px_per_unit=2)
end
