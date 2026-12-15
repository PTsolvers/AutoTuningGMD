# 1D Poisson: dynamic relaxation with FDM and FCFV

using CairoMakie, LinearAlgebra, MathTeXEngine, DynamicRelaxationTools
Makie.update_theme!( fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Poisson equation
# q = -k*dTdx
# 0 = dqdx - b 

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

function λmin_Rayleigh(R, R0, ∂u∂τ, PC, α, β)
    Δu = (α/β) .* (∂u∂τ .- R./PC)
    return abs(sum(Δu .* (R .- R0))) / sum(Δu .* PC .* Δu)
end

ardr_coefficients(k, Δτ) = (β = (k-1)/(k+2); (Δτ^2*(1+β)/2, β))

function Residual_FD_1D!(R, u, q, k, b, uBC, Δx)
    # Set boundary conditions
    u[1]   = 2*uBC.W - u[2]
    u[end] = 2*uBC.E - u[end-1]
    # Flux
    @views q .= .-k .* (u[2:end] .- u[1:end-1]) ./ Δx
    # Residual
    @views R .= .-(q[2:end] .- q[1:end-1]) ./ Δx .- b
    return nothing
end

function Residual_FCFV_1D!(f,H,Hel,kel,qxel,αe,Ωe,Γ,τ,nx1,nx2)
    f     .= 0.0
    # per elemem
    Hel   .= 0.
    qxel  .= 0.
 
    # W
    Hel  .+= Γ*τ*H[1:end-1]/αe
    qxel .-= kel.*Γ.*nx1.*H[1:end-1]/Ωe
    # E
    Hel  .+= Γ*τ*H[2:end-0]/αe
    qxel .-= kel.*Γ.*nx2.*H[2:end-0]/Ωe
    # Residual at each face
    f   .-= (nx1.*qxel[1:end-1] .+ τ*(Hel[1:end-1] .- H[2:end-1]))  # from west element
    f   .-= (nx2.*qxel[2:end-0] .+ τ*(Hel[2:end-0] .- H[2:end-1]))  # from east element
    return nothing
end

function main_FCFV(;ncx, variable_coefficient, preconditioning, tol, c_fact, nout, ardr=false, nrestart=10)

    # Definition of computation domain
    L    = 1.0
    Δx   = L/ncx
    xc   = LinRange(-L/2+Δx/2, L/2-Δx/2, ncx)
    xv   = LinRange(-L/2, L/2, ncx+1)

    # Boundaries conditions
    uBC  = (W=1.0, E=2.0)
    
    # Allocations
    b    = zeros(ncx+0)
    k    =  ones(ncx+0)
    uh   = zeros(ncx+1)
    R    = zeros(ncx-1)
    R0   = zeros(ncx-1)
    ∂u∂τ = zeros(ncx-1)

    # FCFV
    τ         = 1.0  # face stabilisation parameter
    Γ         = 1.0  # face length
    nx1       = -1.0  # face normal to W
    nx2       = 1.0  # face normal to E
    qxel      = zeros(ncx)  # flux on elements
    uel       = zeros(ncx)  # solution on elements
    Ωe        = Δx  # element volume = spacing in 1D
    αe        = 2*Γ*τ  # in 1D, 2 faces will contribute
    uh[1]     = uBC.W  # set BC values
    uh[end]   = uBC.E  # set BC values

    # Coefficient
    if variable_coefficient
        k    = @.  1 + 100 * ( (1 + exp(-200 * (xc + 0.1)))^(-1)  - (1 + exp(-200 * (xc - 0.1)))^(-1) )    
    end

    # Initiate
    ∂u∂τ .= 0.0

    # Diagonal preconditioner and maximum eigenvalue
    PC, λmax = preconditioner_and_λmax(preconditioning, Residual_FCFV_1D!, uh, 2:ncx, uel, k, qxel, αe, Ωe, Γ, τ, nx1, nx2)

    # Pseudo time step is proportional to λmax
    Δτ    = 2 / sqrt(λmax) * 0.99

    # Damping coefficient is proportional to λmin
    λmin  = 0.  # wild guess
    c     = 2*sqrt.(λmin)*0.5
    α     = 2 .* Δτ^2 ./ (2 .+ c.*Δτ)
    β     = (2 .- c.*Δτ) ./ (2 .+ c.*Δτ)  

    # Iteration loop
    iter = 0
    k_rs = 0  # AR-DR: iterations since last restart
    err_vec, iter_vec = [], []
    sc = StoppingCriterion(; rtol=tol, measures=:rel)  # ‖R‖/‖R⁰‖, reference: first residual

    while !sc.converged

        # Increment iteration count
        iter  += 1

        # Previous residual
        R0    .= R  

        # Residual
        Residual_FCFV_1D!(R, uh, uel, k, qxel, αe, Ωe, Γ, τ, nx1, nx2)
       
        # AR-DR: momentum ramp with adaptive restart
        if ardr
            # restart test
            k_rs = (iter > 1 && mod(iter, nrestart) == 0 && sum(R .* ∂u∂τ) < 0) ? 1 : k_rs + 1
            α, β = ardr_coefficients(k_rs, Δτ)
        end

        # Pseudo-rate update
        ∂u∂τ        .= β*∂u∂τ .+ R./PC  # Achtung

        # Solution update
        uh[2:end-1] .+= α*∂u∂τ

        if mod(iter, nout)==0 || iter==1
            # Residual check
            residual_error!(sc, R)
            push!(err_vec, sc.rel[1])
            push!(iter_vec, iter)
            isnan(sc.err) && error("nan $(iter)")
            ardr && continue
            # Rayleigh quotient
            (iter > 1 && !ardr) && (λmin = λmin_Rayleigh(R, R0, ∂u∂τ, PC, α, β))
            # Dynamic evaluation of PT iteration parameters
            c = 2*sqrt.(λmin)*c_fact
            α = 2 .* Δτ^2 ./ (2 .+ c.*Δτ)
            β = (2 .- c.*Δτ) ./ (2 .+ c.*Δτ)
        end
    end

    return (xc=xc, xv=xv, ue=uel, uh=uh, k=k, b=b, PC=PC, λmax=λmax), err_vec, iter_vec

end 

function main_FD(;ncx, variable_coefficient, preconditioning, tol, c_fact, nout, ardr=false, nrestart=10)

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
    q    = zeros(ncx+1)
    k    =  ones(ncx+1)
    R    = zeros(ncx+0)
    R0   = zeros(ncx+0)
    ∂u∂τ = zeros(ncx+0)

    # Coefficient
    if variable_coefficient
        k    = @.  1 + 100 * ( (1 + exp(-200 * (xv + 0.1)))^(-1)  - (1 + exp(-200 * (xv - 0.1)))^(-1) )    
    end

    # Initiate
    u    .= 0.0
    ∂u∂τ .= 0.0

    # Diagonal preconditioner and maximum eigenvalue
    PC, λmax = preconditioner_and_λmax(preconditioning, Residual_FD_1D!, u, 2:ncx+1, q, k, b, uBC, Δx)
    
    # Pseudo time step is proportional to λmax
    Δτ    = 2 / sqrt(λmax) * 0.99

    # Damping coefficient is proportional to λmin
    λmin  = 0.  # wild guess
    c     = 2*sqrt.(λmin)*0.5
    α     = 2 .* Δτ^2 ./ (2 .+ c.*Δτ)
    β     = (2 .- c.*Δτ) ./ (2 .+ c.*Δτ)  

    # Iteration loop
    iter = 0
    k_rs = 0  # AR-DR: iterations since last restart
    err_vec, iter_vec = [], []
    sc = StoppingCriterion(; rtol=tol, measures=:rel)  # ‖R‖/‖R⁰‖, reference: first residual

    while !sc.converged

        # Increment iteration count
        iter  += 1

        # Previous residual
        R0    .= R  

        # Residual
        Residual_FD_1D!(R, u, q, k, b, uBC, Δx)

        # AR-DR: momentum ramp with adaptive restart
        if ardr
            # restart test
            k_rs = (iter > 1 && mod(iter, nrestart) == 0 && sum(R .* ∂u∂τ) < 0) ? 1 : k_rs + 1
            α, β = ardr_coefficients(k_rs, Δτ)
        end

        # Pseudo-rate update
        ∂u∂τ        .= β*∂u∂τ .+ R./PC  # Achtung

        # Solution update
        u[2:end-1] .+= α*∂u∂τ

        if mod(iter, nout)==0 || iter==1
            # Residual check
            residual_error!(sc, R)
            push!(err_vec, sc.rel[1])
            push!(iter_vec, iter)
            isnan(sc.err) && error("nan $(iter)")
            ardr && continue
            # Rayleigh quotient
            (iter > 1 && !ardr) && (λmin = λmin_Rayleigh(R, R0, ∂u∂τ, PC, α, β))
            # Dynamic evaluation of PT iteration parameters
            c = 2*sqrt.(λmin)*c_fact
            α = 2 .* Δτ^2 ./ (2 .+ c.*Δτ)
            β = (2 .- c.*Δτ) ./ (2 .+ c.*Δτ)
        end
    end

    return (xc=xc, xv=xv, u=u, k=k, b=b, PC=PC, λmax=λmax), err_vec, iter_vec

end 

# -------------------------------------------------------#

let
    ncx    = 400
    c_fact = 0.9

    # Case 2: variable coefficient
    sol, err_vec, iter_vec = main_FD(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    display(maximum(iter_vec))

    sol_FCFV, err_vec, iter_vec = main_FCFV(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    display(maximum(iter_vec))

    # Visualization
    fig = Figure(size = (500, 500), fontsize=18)
    ax1 = Axis(fig[1, 1], title=L"$$ (a) Solution field", xlabel=L"$x$", ylabel=L"$u$")
    scatter!(ax1, sol.xc[1:10:end], sol.u[2:10:end-1], label=L"$$FDM", color=:blue)
    lines!(ax1, sol_FCFV.xc[1:10:end], sol_FCFV.ue[1:10:end], color=:black, label=L"$$FCFV")
    # lines!(ax1, sol_FCFV.xv[1:10:end], sol_FCFV.uh[1:10:end], label=L"u", color=:orange)
    axislegend(ax1, position = :lt, framevisible=false, labelsize=14)  # right-top


    ax2 = Axis(fig[1, 2], title=L"$$ (b) Coefficient", xlabel=L"$x$", ylabel=L"$k$")
    scatter!(ax2, sol.xv, sol.k, label=L"$$FDM", color=:blue)
    lines!(ax2, sol.xc, sol_FCFV.k, label=L"$$FCFV", color=:black)
    # axislegend(ax2, position = :lt, framevisible=false, labelsize=14)  # right-top

    # -------------------------------------------------------#

    ax3 = Axis(fig[2, 1], title=L"$$ (c) Convergence history", xlabel=L"$10^3$ iterations", ylabel=L"$\log_{10}$ relative residual")

    # Variable coefficient
    ncx = 200
    sol, err_vec, iter_vec = main_FD(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    scatter!(ax3, iter_vec./1000, log10.(err_vec), label=L"$$ncx = 200", color=:blue)

    sol_FCFV, err_vec, iter_vec = main_FCFV(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    lines!(ax3, iter_vec./1000, log10.(err_vec), color=:black)

    ncx = 400
    sol, err_vec, iter_vec = main_FD(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    scatter!(ax3, iter_vec./1000, log10.(err_vec), label=L"$$ncx = 400", color=:green)

    sol_FCFV, err_vec, iter_vec = main_FCFV(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    lines!(ax3, iter_vec./1000, log10.(err_vec), color=:black)

    ncx = 800
    sol, err_vec, iter_vec = main_FD(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    scatter!(ax3, iter_vec./1000, log10.(err_vec), label=L"$$ncx = 800", color=:orange)

    sol_FCFV, err_vec, iter_vec = main_FCFV(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
    lines!(ax3, iter_vec./1000, log10.(err_vec), color=:black)

    axislegend(ax3, position = :rt, framevisible=false, labelsize=14)  # right-top

    # #-------------------------------------------------------#

    ax4 = Axis(fig[2, 2], title=L"$$ (d) Scaling", xlabel=L"$\log_{10}$ resolution", ylabel=L"$\log_{10}$ iterations")

    ncx             = 100:100:2000
    iter_count_FD   = zeros(length(ncx)) 
    iter_count_FCFV = zeros(length(ncx)) 

    for n in eachindex(ncx)
        sol, err_vec, iter_vec = main_FD(; ncx=ncx[n], variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
        iter_count_FD[n]   = maximum(iter_vec)
        sol, err_vec, iter_vec = main_FCFV(; ncx=ncx[n], variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100)
        iter_count_FCFV[n] = maximum(iter_vec)
    end

    scatter!(ax4, log10.(ncx), log10.(iter_count_FD), color=:blue, label=L"$$FDM")
    lines!(ax4, log10.(ncx), log10.(ncx).+1, linestyle=:dash, color=:black, label=L"$$O(1)")
    lines!(ax4, log10.(ncx), log10.(iter_count_FCFV), color=:black, label=L"$$FCFV")
    ylims!(2.9,5.2)
    axislegend(ax4, position = :lt, framevisible=false, labelsize=14, nbanks=2)  # right-top

    isinteractive() && display(fig)
    save(joinpath(@__DIR__, "..", "img", "BasicDyRel.png"), fig, px_per_unit = 4) 
end
# -------------------------------------------------------#

let
    c_fact = 0.9
    run(main, ncx, ardr) = main(; ncx=ncx, variable_coefficient=true, preconditioning=true, tol=1e-10, c_fact=c_fact, nout=100, ardr=ardr)

    fig = Figure(size = (1000, 450), fontsize=18)

    # (a) Convergence history (FD: DYREL solid, AR-DR dashed)
    ax1 = Axis(fig[1, 1], title=L"$$ (a) Convergence history (FD)", xlabel=L"$10^3$ iterations", ylabel=L"$\log_{10}$ relative residual")
    for (ncx, col) in ((200, :blue), (400, :green), (800, :orange))
        _, err_vec, iter_vec = run(main_FD, ncx, false)
        lines!(ax1, iter_vec./1000, log10.(err_vec), color=col, label=L"$$DYREL, ncx = %$(ncx)")
        _, err_vec, iter_vec = run(main_FD, ncx, true)
        lines!(ax1, iter_vec./1000, log10.(err_vec), color=col, linestyle=:dash, label=L"$$AR-DR, ncx = %$(ncx)")
    end
    axislegend(ax1, position = :rt, framevisible=false, labelsize=12)

    # (b) Scaling of the iteration count with resolution
    ax2 = Axis(fig[1, 2], title=L"$$ (b) Scaling", xlabel=L"$\log_{10}$ resolution", ylabel=L"$\log_{10}$ iterations")
    ncx  = 100:100:2000
    iters = Dict((m, a) => zeros(length(ncx)) for m in (:FD, :FCFV), a in (false, true))
    for n in eachindex(ncx), a in (false, true)
        iters[(:FD,   a)][n] = maximum(run(main_FD,   ncx[n], a)[3])
        iters[(:FCFV, a)][n] = maximum(run(main_FCFV, ncx[n], a)[3])
    end
    scatter!(ax2, log10.(ncx), log10.(iters[(:FD,   false)]), color=:blue, label=L"$$DYREL FDM")
    lines!(  ax2, log10.(ncx), log10.(iters[(:FCFV, false)]), color=:blue, label=L"$$DYREL FCFV")
    scatter!(ax2, log10.(ncx), log10.(iters[(:FD,   true)]),  color=:red, marker=:utriangle, label=L"$$AR-DR FDM")
    lines!(  ax2, log10.(ncx), log10.(iters[(:FCFV, true)]),  color=:red, label=L"$$AR-DR FCFV")
    lines!(  ax2, log10.(ncx), log10.(ncx).+1, linestyle=:dash, color=:black, label=L"$$O(1)")
    axislegend(ax2, position = :lt, framevisible=false, labelsize=12)

    isinteractive() && display(fig)
    save(joinpath(@__DIR__, "..", "img", "BasicDyRel_vs_ARDR.png"), fig, px_per_unit = 4)
end
