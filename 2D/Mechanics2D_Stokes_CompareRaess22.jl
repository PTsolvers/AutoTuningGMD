# 2D Stokes inclusion (Räss et al., 2022): Powell-Hestenes + dynamic relaxation

# Initialisation
using Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using ParallelStencil, ParallelStencil.FiniteDifferences2D
@init_parallel_stencil(Threads, Float64, 2)
using CairoMakie
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Macros
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)
@views    av(A) = 0.25*(A[1:end-1,1:end-1].+A[2:end,1:end-1].+A[1:end-1,2:end].+A[2:end,2:end])
@views av_xa(A) =  0.5*(A[1:end-1,:].+A[2:end,:])
@views av_ya(A) =  0.5*(A[:,1:end-1].+A[:,2:end])
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) ) 
@views function maxloc!(A2, A)
    A2[2:end-1,2:end-1] .= max.(max.(max.(A[1:end-2,2:end-1], A[3:end,2:end-1]), A[2:end-1,2:end-1]), max.(A[2:end-1,1:end-2], A[2:end-1,3:end]))
    A2[[1,end],:] .= A2[[2,end-1],:]; A2[:,[1,end]] .= A2[:,[2,end-1]]
end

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
@views function Stokes2D(n, solver, noisy; estimator=:lanczos, c_fact=0.7, 𝐶=0.99, nout=100, ph_inner=:fixed, σ_inner=0.3, rel_drop=7e-3,
                         nc=255, precond=:jacobi, show=true)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    # Physics
    Lx, Ly  = 10., 10.  # domain size
    r       = 1.0  # inclusion radius
    ηi      = 1e-3  # inclusion viscosity
    εbg     =-1.0  # background strain-rate
    smooth  = 10  # like in Raess et al., 2022
    # Numerics
    ncx, ncy = nc, nc  # numerical grid resolution
    nt       = 1  # number of time steps
    ϵ        = 1e-6  # tolerance
    iterMax  = 2e5  # max number of iters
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
    Txx0    = zeros(ncx  ,ncy  )
    Tyy0    = zeros(ncx  ,ncy  )
    Txy0    = zeros(ncx+1,ncy+1)
    Rx      = zeros(ncx-1,ncy  )
    Ry      = zeros(ncx  ,ncy-1)
    Rp      = zeros(ncx  ,ncy  )
    Rx0     = zeros(ncx-1,ncy  )
    Ry0     = zeros(ncx  ,ncy-1)
    ∂Vx∂τ   = zeros(ncx-1,ncy  )
    ∂Vy∂τ   = zeros(ncx  ,ncy-1)
    ηc      = zeros(ncx  ,ncy  )
    ηv      = zeros(ncx+1,ncy+1)
    ηc_sharp = zeros(ncx  ,ncy  )
    ηv_sharp = zeros(ncx+1,ncy+1)
    # Initialisation
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    (Xvx,Yvx) = ([x for x=xv,y=yce], [y for x=xv,y=yce])
    (Xvy,Yvy) = ([x for x=xce,y=yv], [y for x=xce,y=yv])
    # Circular inclusion
    ηc_sharp .= 1.0; ηc_sharp[xc.^2 .+ (yc').^2 .< r^2] .= ηi
    ηc     .= ηc_sharp
    for ism=1:smooth
        @parallel smooth!(ηc, ηc_sharp, 1.0)
        ηc_sharp, ηc = ηc, ηc_sharp
    end
    ηv[2:end-1,2:end-1] = av(ηc)
    # Select penalty γ
    n = length(ηc)
    γ = ph_penalty(ηc)
    # Fields and parameters needed by the residual function
    A = (; Pt, ∇V, Exx, Eyy, Exy, Txx, Tyy, Txy, ηc, ηv)
    p = (; Δx, Δy, γ)
    # Diagonal preconditioner and maximum eigenvalue
    PCx, PCy, λmax = preconditioner_and_λmax(Vx, Vy, A, p; estimator)
    if precond === :fsai     # FSAI preconditioner (DynamicRelaxationTools): coefficients, λmax of G A Gᵀ
        Mf, λmax = fsai_and_λmax(Residual_Stokes2D_DR!, (zero(Rx), zero(Ry)), (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), A, p)
    end
    # DR parameters
    dr = DRParams(; c_fact, 𝐶, nout)
    ph = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    set_λmax!(dr, λmax)
    @show λmax, dr.Δτ
    # Initial condition
    Vx     .=   εbg.*Xvx
    Vy     .= .-εbg.*Yvy
    Vx[2:end-1,:] .= 0  # ensure non zero initial pressure residual
    Vy[:,2:end-1] .= 0  # ensure non zero initial pressure residual
    # Time loop
    t=0.0; evo_t=[]; evo_Txx=[]; iter=0; err_glob=1.0; t_loop_all=0.0
    @views for it = 1:nt
        # Stopping (ϵ*sc.err is the error): global (Vx, Vy, ∇V), DR solves (Vx, Vy); references at the first check
        sc_g  = StoppingCriterion(; rtol=ϵ, measures=:rel)
        sc_dr = StoppingCriterion(; rtol=ϵ, measures=:rel)
        iter=0; err_glob=1.0; err_PT=1.0; ePt=1.0; err_evo_V=[]; err_evo_P=[]; err_evo_it=[]
        Txx0.=Txx; Tyy0.=Tyy; Txy0.=Txy
        t_loop = @elapsed for itPH = 1:100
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
                if precond === :jacobi
                    # λmin update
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
                    ph_check!(ph, err_PT, hypot(norm(Rx), norm(Ry)), ph.balanced ? penalty_jump_norm(γ.*∇V, Δx, Δy) : 0.0)
                    push!(err_evo_V, err_PT); push!(err_evo_P, ePt); push!(err_evo_it, iter)
                    noisy ? @printf("it = %d, iter = %d, err = %1.3e norm[Rx=%1.3e, Ry=%1.3e] \n", it, iter, err_glob, norm(Rx), norm(Ry)) : nothing
                end
            end
            @printf("it = %04d, itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e norm[V=%1.3e, ∇V=%1.3e] \n", it, itPH, iter, iter/ncx, err_glob, err_PT, ePt)
            Pt .+= γ.*(.-∇V)
            invalidate!(dr)
        end
        push!(evo_t, t); push!(evo_Txx, maximum(Txx))

        t_loop_all += t_loop
        @printf("%s: λmax = %1.3e, %d iterations, iter/nx = %.1f, %.2f s (%.2f μs/iteration)\n",
                precond, λmax, iter, iter/ncx, t_loop, 1e6*t_loop/iter)
        show || continue
        # Plotting
        fig = Figure(size=(900, 750))
        ax1 = Axis(fig[1, 1], aspect=DataAspect(), title=L"$P$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax1, xc, yc, Pt, colormap=:inferno); Colorbar(fig[1, 2], hm)
        ax2 = Axis(fig[1, 3], aspect=DataAspect(), title=L"$V_y$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax2, xc, yv, Vy[2:end-1,:], colormap=:inferno); Colorbar(fig[1, 4], hm)
        ax3 = Axis(fig[2, 1], aspect=DataAspect(), title=L"$\log_{10}\,\eta$", xlabel=L"$x$", ylabel=L"$y$")
        hm  = heatmap!(ax3, xc, yc, log10.(ηc), colormap=:inferno); Colorbar(fig[2, 2], hm)
        ax4 = Axis(fig[2, 3], title="Convergence", xlabel="DR iterations", ylabel=L"$\log_{10}$ error")
        lines!(ax4, Float64.(err_evo_it), log10.(Float64.(err_evo_V)), label=L"$V$")
        lines!(ax4, Float64.(err_evo_it), log10.(Float64.(err_evo_P)), label=L"$P$")
        hlines!(ax4, log10(ϵ), color=:black, linestyle=:dash, label="Tolerance")
        axislegend(ax4)
        isinteractive() && display(fig)
        save(joinpath(@__DIR__, "..", "img", "Mechanics2D_Stokes_CompareRaess22.png"), fig, px_per_unit=2)

        @show iter, iter/ncx
        n   = length(ηc)
        @show η_h = 1.0 / sum(1.0/n ./ηc)
        @show η_g = exp( sum( 1.0/n*log.(ηc)))
        @show η_a = mean(ηc)
        
    end
    return (; iter, ncx, λmax, err_glob, t_loop=t_loop_all, Pt=copy(Pt))
end

n = 8
Stokes2D(n, :DYREL, false)
