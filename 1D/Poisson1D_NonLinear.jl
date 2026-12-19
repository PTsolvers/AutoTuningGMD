# 1D nonlinear Poisson: dynamic relaxation
# Poisson equation
# q = -k*dTdx
# 0 = dqdx - b x

using CairoMakie, LinearAlgebra, MathTeXEngine, Printf, DynamicRelaxationTools
Makie.update_theme!( fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

@views function non_linearity!(k, ∂u∂x, u, k_ref, Δx; n=0.9, ε=1e-6)
    ∂u∂x  .= diff(u, dims=1) / Δx
    k     .= k_ref .* (∂u∂x.^2 .+ ε^2).^((1/n-1)/2)  .+ k_ref
end

function preconditioner_and_λmax(preconditioning, res!, u, inner, args...; estimator=:gershgorin, k=20)
    x      = view(u, inner)
    R      = zeros(length(x))
    res_x! = (R, x, args...) -> res!(R, parent(x), args...)  # DynamicRelaxationTools interface
    if estimator === :gershgorin
        g    = λmax_gershgorin(res_x!, R, x, args...; preconditioned=preconditioning)
        PC   = preconditioning ? abs.(g.D) : ones(length(x))
        λmax = g.λmax
    elseif estimator === :lanczos
        pc   = diagonal_preconditioner(res_x!, R, x, args...)
        PC   = preconditioning ? copy(pc.P) : ones(length(x))
        λmax = λmax_lanczos(res_x!, R, x, args...; D = preconditioning ? pc.D : nothing, k, bound=:ritz).λmax
    end
    return PC, λmax
end


function Residual_FD_1D!(R, u, q, k, b, uBC, Δx,   ∂u∂x, k_ref, nonlinear, n, kt=k, rel=nothing)
    # Set boundary conditions
    u[1]   = 2*uBC.W - u[2]
    u[end] = 2*uBC.E - u[end-1]
    # Non linear coefficient, relaxed towards k(u)
    if nonlinear
        non_linearity!(kt, ∂u∂x, u, k_ref, Δx, n=n)
        rel === nothing || relax!(k, kt, rel)
    end
    # Flux
    @views q .= .-k .* (u[2:end] .- u[1:end-1]) ./ Δx
    # Residual
    @views R .= .-(q[2:end] .- q[1:end-1]) ./ Δx .- b
    return nothing
end

function main(; n=1.0, ncx, preconditioning, tol, 𝐶, c_fact, nout, ardr=false, nrestart=10, estimator=:lanczos, verbose=true, itmax=10^6,
              rel_mode=:linear, rel_θ=0.5, pevery=20, precond=:jacobi)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    precond === :fsai && !preconditioning && throw(ArgumentError("precond = :fsai requires preconditioning = true"))
    # Definition of computation domain
    L    = 1.0
    Δx   = L/ncx
    xc   = LinRange(-L/2+Δx/2, L/2-Δx/2, ncx)
    xv   = LinRange(-L/2, L/2, ncx+1)
    # Boundaries conditions
    uBC  = (W=1.0, E=2.0)
    # Allocations
    b    = zeros(ncx+0)
    u    = zeros(ncx+2)
    ∂u∂x = zeros(ncx+1)
    k    = zeros(ncx+1) 
    q    = zeros(ncx+1)
    k    =  ones(ncx+1)
    R    = zeros(ncx+0)
    R0   = zeros(ncx+0)
    kt   = zeros(ncx+1)
    rel  = Relaxation(; mode=rel_mode, θ=rel_θ)
    ∂u∂τ = zeros(ncx+0)
    # Coefficient
    k    = @.  1 + 100 * ( (1 + exp(-200 * (xv + 0.1)))^(-1)  - (1 + exp(-200 * (xv - 0.1)))^(-1) )    
    k_ref = copy(k)
    # Initialise
    u    .= 0.0
    ∂u∂τ .= 0.0
    # Diagonal preconditioner and maximum eigenvalue
    non_linearity!(k, ∂u∂x, u, k_ref, Δx, n=n)
    PC, λmax = preconditioner_and_λmax(preconditioning, Residual_FD_1D!, u, 2:ncx+1, q, k, b, uBC, Δx, ∂u∂x, k_ref, false, n; estimator)
    # FSAI: frozen (linearised) residual, coefficients and λmax of G A Gᵀ
    res_x! = (R, x, args...) -> Residual_FD_1D!(R, parent(x), args...)
    fargs  = () -> (q, k, b, uBC, Δx, ∂u∂x, k_ref, false, n)
    Rw     = zeros(ncx)
    fsai_λmax!(Mf) = (fsai_preconditioner!(Mf, res_x!, Rw, view(u, 2:ncx+1), fargs()...);
                      λmax_lanczos(res_x!, Rw, view(u, 2:ncx+1), fargs()...; M=Mf, k=20, bound=:ritz).λmax)
    if precond === :fsai
        Mf = FSAIPreconditioner(Rw, view(u, 2:ncx+1)); λmax = fsai_λmax!(Mf)
    end
    # DR parameters
    p = DRParams(; c_fact, 𝐶, nout, ardr, nrestart)
    set_λmax!(p, λmax)
    # Iteration loop
    iter = 0
    err_vec, iter_vec = [], []
    sc = StoppingCriterion(; rtol=tol, measures=:rel)  # ‖R‖/‖R⁰‖, reference: first residual
    while !sc.converged && iter < itmax
        # Increment iteration count
        iter  += 1
        # Residual
        Residual_FD_1D!(R, u, q, k, b, uBC, Δx, ∂u∂x, k_ref, true, n, kt, rel)
        if precond === :jacobi
            # λmin or AR-DR coefficients
            update_dr_parameters!(p, R, R0, ∂u∂τ, PC, iter)
            # Pseudo-rate update
            ∂u∂τ        .= p.β*∂u∂τ .+ R./PC  # Achtung
            # Solution update
            u[2:end-1] .+= p.α*∂u∂τ
        else
            update_dr_parameters!(p, R, R0, ∂u∂τ, Mf, iter)
            dr_update!(view(u, 2:ncx+1), ∂u∂τ, R, Mf, p)
        end
        if mod(iter, nout)==0 || iter==1
            # Residual check
            residual_error!(sc, R)
            err = sc.rel[1]
            verbose && @printf("DR iter. %05d --- r = %2.1e\n", iter, err)
            push!(err_vec, err)
            push!(iter_vec, iter)
            (isnan(err) || err > 1e10) && (verbose && println("diverged at iter $(iter)"); return (xc=xc, xv=xv, u=u, k=k, b=b, PC=PC, λmax=λmax), err_vec, iter_vec)
            # Diagonal preconditioner and maximum eigenvalue
            PC, λmax = preconditioner_and_λmax(preconditioning, Residual_FD_1D!, u, 2:ncx+1, q, k, b, uBC, Δx, ∂u∂x, k_ref, false, n; estimator)
            precond === :fsai && (λmax = fsai_λmax!(Mf))
            set_λmax!(p, λmax)
        elseif preconditioning && mod(iter, pevery)==0
            # Diagonal preconditioner only (follows the relaxed coefficient)
            PC .= diagonal_preconditioner((R, x, args...) -> Residual_FD_1D!(R, parent(x), args...), zeros(ncx), view(u, 2:ncx+1), q, k, b, uBC, Δx, ∂u∂x, k_ref, false, n).P
            precond === :fsai && fsai_preconditioner!(Mf, res_x!, Rw, view(u, 2:ncx+1), fargs()...)
        end
    end

    return (xc=xc, xv=xv, u=u, k=k, b=b, PC=PC, λmax=λmax, iter=iter), err_vec, iter_vec
end 

# -------------------------------------------------------#

let
    n      = 1.5
    ncx    = 800
    𝐶      = 0.9
    c_fact = 0.9
    sol, err_vec, iter_vec = main(; n = n, ncx=ncx, ardr=true, preconditioning=true, tol=1e-10, 𝐶=𝐶, c_fact=c_fact, nout=100)
    # Figure
    fig = Figure(size=(1100, 380), fontsize=16)
    ax1 = Axis(fig[1, 1], title=L"$$(a) Solution", xlabel=L"$x$", ylabel=L"$u$")
    lines!(ax1, sol.xc, sol.u[2:end-1], color=:black)
    ax2 = Axis(fig[1, 2], title=L"$$(b) Coefficient", xlabel=L"$x$", ylabel=L"$\log_{10}\, k$")
    lines!(ax2, sol.xv, log10.(sol.k), color=:black)
    ax3 = Axis(fig[1, 3], title=L"$$(c) Convergence", xlabel=L"$10^3$ DR iterations", ylabel=L"$\log_{10}$ relative residual")
    lines!(ax3, iter_vec./1000, log10.(err_vec), color=:black)
    isinteractive() && display(fig)
    save(joinpath(@__DIR__, "..", "img", "Poisson1D_NonLinear.png"), fig, px_per_unit=2)
end