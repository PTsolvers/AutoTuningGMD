# 2D two-phase poro-visco-elastic inclusion in pure shear: Powell-Hestenes + dynamic relaxation
#   - porosity from the solid mass balance in conservative form (Schmalholz et al. 2023, eq. A2), dτ_Φ = θΦ Δt
#   - Pf from the total mass balance in conservative form, preconditioned by subtracting (1-Φ)*RPt
#   - Pt from the Powell-Hestenes (PH) iterations on RPt (solid mass balance + compaction law)
#   - compressible densities ρf(Pf), ρs(Ps); solid pressure Ps = (Pt - Φ Pf)/(1-Φ)
#   - visco-elastic porosity rate dΦ/dt = (Pf-Pt)/ηΦ + (dPf/dt - dPt/dt)/KΦ
#   - Kozeny-Carman permeability with log-space relaxation Φ_rel
#   - advection (implicit, first-order upwind, solid velocity Vs), one discrete operator for everything:
#       * mass balances: upwind face values in the fluxes  ∇⋅(A Vs)  (conservative)
#       * material derivatives: DA/Dt = (A - A0)/Δt + adv(A),  adv(A) = ∇⋅(A Vs)|_upwind - A ∇⋅Vs
#         (exact discrete identity: conservative upwind flux = adv + A ∇⋅V, same ∇⋅V as the momentum/RPt)
#       * applied to Pt, Pf, Ps, Φ (compaction law / RPt) and to the deviatoric stresses (no objective rotation)
#       * old fields (Pt0, Pf0, Φ0, τ0, old masses) are NOT advected: the transport is in the implicit terms
#       * all terms are evaluated with the current iterates -> backward Euler + implicit upwind at convergence
#         (the stress advection is lagged by one DR iteration, which vanishes at convergence)
#       * ghost values for advection: zero gradient (inflow carries the boundary cell value)
#   - two DR blocks (V and Pf), each with its own preconditioner (Jacobi or FSAI) and λmax from DynamicRelaxationTools,
#     linearised at the current state and refreshed at each time step

# Initialisation
using CairoMakie, Printf, Statistics, LinearAlgebra, DynamicRelaxationTools
using MathTeXEngine
Makie.update_theme!(fonts = (regular = texfont(), bold = texfont(:bold), italic = texfont(:italic)))

# Macros
# av, av_xa, av_ya are lazy (Broadcasted objects, no array is created): `B .= av(A)` fuses into B without allocating
@views    av(A) = Broadcast.broadcasted((a, b, c, d) -> 0.25*(a + b + c + d), A[1:end-1,1:end-1], A[2:end,1:end-1], A[1:end-1,2:end], A[2:end,2:end])
@views av_xa(A) = Broadcast.broadcasted((a, b) -> 0.5*(a + b), A[1:end-1,:], A[2:end,:])
@views av_ya(A) = Broadcast.broadcasted((a, b) -> 0.5*(a + b), A[:,1:end-1], A[:,2:end])
@views av4_harm(A) = 1.0./( 0.25.*(1.0./A[1:end-1,1:end-1].+1.0./A[2:end,1:end-1].+1.0./A[1:end-1,2:end].+1.0./A[2:end,2:end]) )
# Norm of the PH update jump
@views penalty_jump_norm(γRp, Δx, Δy) = sqrt(sum(abs2, diff(γRp, dims=1))/Δx^2 + sum(abs2, diff(γRp, dims=2))/Δy^2)
inn(A)     = view(A, 2:size(A,1)-1, 2:size(A,2)-1)   # physical cells of a centroid array
rms(A)     = sqrt(mean(abs2, A))

# Ghost cells of a centroid field: zero gradient
@views function bc_centroids!(A)
    A[1,:] .= A[2,:]; A[end,:] .= A[end-1,:]
    A[:,1] .= A[:,2]; A[:,end] .= A[:,end-1]
    return A
end

# Ghost cells of the fluid pressure: Dirichlet, Pf = 0 on the boundary faces
@views function bc_Pf!(Pf)
    Pf[1,:] .= .-Pf[2,:]; Pf[end,:] .= .-Pf[end-1,:]
    Pf[:,1] .= .-Pf[:,2]; Pf[:,end] .= .-Pf[:,end-1]
    return Pf
end

# Upwind advective term adv(A) = Vs⋅∇A on a control-volume grid.
#   A: padded field (nx+2, ny+2) (ghosts used for inflow), Vxf: face velocities (nx+1, ny), Vyf: (nx, ny+1)
#   R: result (nx, ny). Satisfies  Σ_faces(V A_upwind)/Δ = R + A ∇⋅V  exactly (see upwind_flux!)
function adv!(R, A, Vxf, Vyf, Δx, Δy)
    nx, ny = size(R)
    _Δx, _Δy = 1/Δx, 1/Δy
    @inbounds for j in 1:ny, i in 1:nx
        a       = A[i+1,j+1]
        vW, vE  = Vxf[i,j], Vxf[i+1,j]
        vS, vN  = Vyf[i,j], Vyf[i,j+1]
        aW      = vW > 0 ? A[i  ,j+1] : a
        aE      = vE < 0 ? A[i+2,j+1] : a
        aS      = vS > 0 ? A[i+1,j  ] : a
        aN      = vN < 0 ? A[i+1,j+2] : a
        R[i,j]  = (vE*(aE - a) - vW*(aW - a))*_Δx + (vN*(aN - a) - vS*(aS - a))*_Δy
    end
    return R
end

# Upwind advective fluxes F = Vs A_upwind on the faces of the centroid grid (A padded with ghosts)
@views function upwind_flux!(Fx, Fy, A, Vx, Vy)
    Fx .= max.(Vx[:,2:end-1], 0.0).*A[1:end-1,2:end-1] .+ min.(Vx[:,2:end-1], 0.0).*A[2:end,2:end-1]
    Fy .= max.(Vy[2:end-1,:], 0.0).*A[2:end-1,1:end-1] .+ min.(Vy[2:end-1,:], 0.0).*A[2:end-1,2:end]
    return nothing
end

# Zero-gradient padded copy of a centroid field (for advection: inflow carries the boundary cell value)
@views padded_zg!(Ap, A) = (Ap .= A; bc_centroids!(Ap))
# Zero-gradient padded copy of a vertex field: Ap (nx+2, ny+2), A (nx, ny)
@views padded_vertex_zg!(Ap, A) = (Ap[2:end-1,2:end-1] .= A; bc_centroids!(Ap))

# Material property with a centred circular inclusion, harmonically averaged (mimics PIC interpolation):
# sharp vertex values -> centroids (incl. ghosts), sharp centroid values -> vertices
function inclusion!(Bc, Bv, val0, val_inc, r, xv, yv, xce, yce)
    Av = ifelse.(xv.^2  .+ yv'.^2  .< r^2, val_inc, val0)
    Ac = ifelse.(xce.^2 .+ yce'.^2 .< r^2, val_inc, val0)
    inn(Bc) .= av4_harm(Av); bc_centroids!(Bc)
    Bv      .= av4_harm(Ac)
end

# Residuals of the momentum (RVx, RVy) and total mass (RPf) balances; RPt, RΦ, RPf_cons and the stresses in A.
# Each call is one DR iteration of the local (porosity, permeability) updates and of the lagged stress advection.
# frozen = true: these states are kept, and the residuals are a function of (V, Pf) only (probing, Lanczos).
@views function Residual_PVE!(RVx, RVy, RPf, Vx, Vy, Pf, A, p; frozen=false)
    (; Pt, Pt0, Pf0, Φ, Φ0, Φt, Ps, Ps0, dPtdt, dPfdt, dPsdt, dΦdt, ∇Vc, ρs, ρf, ρt, ρsΦ, ρsΦ_old, ρt_old,
       Exxc, Eyyc, Exyc, Exyv, Txxc, Tyyc, Tzzc, Txyc, Txyv, Txx0c, Tyy0c, Txy0c, Txy0v, RΦ, RPt, RPf_cons, Pt_PH,
       ηc, ηv, ηec, ηev, γ_eff, advPt, advPf, advPs, advΦ, advTxx, advTyy, advTxyc, advTxyv, Azg, Tv_pad, cadv, dτΦ,
       V̄x, V̄y, Φ_fx, Φ_fy, FΦx, FΦy, ρf_x, ρf_y, ρt_x, ρt_y, Qfx, Qfy, qDx, qDy, kηf_x, kηf_y) = A
    (; Δx, Δy, Δt, εbg, xv, yv, Ks, Kf, KΦ, ηΦ, ρs0, ρf0, Φi, n_KC, k_ηf0, Φ_rel, θΦ, RPt_form) = p
    # Boundary conditions: free slip (zero tangential gradient), Pf = 0, zero-gradient ghosts
    Vx[:,1] .= Vx[:,2]; Vx[:,end] .= Vx[:,end-1]
    Vy[1,:] .= Vy[2,:]; Vy[end,:] .= Vy[end-1,:]
    bc_Pf!(Pf); bc_centroids!(Pt); bc_centroids!(Φ)
    # Velocities interpolated to vertices (tangential), with pure shear values on the boundaries
    V̄x[2:end-1,:] .= av(Vx)
    V̄y[:,2:end-1] .= av(Vy)
    V̄x[1,:]   .= 2*εbg*xv[1]   .- V̄x[2,:]
    V̄x[end,:] .= 2*εbg*xv[end] .- V̄x[end-1,:]
    V̄y[:,1]   .=-2*εbg*yv[1]   .- V̄y[:,2]
    V̄y[:,end] .=-2*εbg*yv[end] .- V̄y[:,end-1]
    # Porosity-dependent permeability, relaxed in log space (faces from ghost-padded Φ)
    if !frozen
        Φ_fx  .= av_xa(Φ[:,2:end-1])
        Φ_fy  .= av_ya(Φ[2:end-1,:])
        kηf_x .= exp.((1 - Φ_rel).*log.(kηf_x) .+ Φ_rel.*log.(k_ηf0.*(Φ_fx./Φi).^n_KC))
        kηf_y .= exp.((1 - Φ_rel).*log.(kηf_y) .+ Φ_rel.*log.(k_ηf0.*(Φ_fy./Φi).^n_KC))
    end
    # Darcy flux
    qDx    .= .-kηf_x .* (Pf[2:end,2:end-1] .- Pf[1:end-1,2:end-1])./Δx
    qDy    .= .-kηf_y .* (Pf[2:end-1,2:end] .- Pf[2:end-1,1:end-1])./Δy
    # Divergence and deviatoric strain rate
    inn(∇Vc)  .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .+ (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy
    inn(Exxc) .= (Vx[2:end,2:end-1] .- Vx[1:end-1,2:end-1])./Δx .- 1/3 .*inn(∇Vc)
    inn(Eyyc) .= (Vy[2:end-1,2:end] .- Vy[2:end-1,1:end-1])./Δy .- 1/3 .*inn(∇Vc)
    inn(Exyc) .= 0.5.*((V̄x[2:end-1,2:end] .- V̄x[2:end-1,1:end-1])./Δy .+ (V̄y[2:end,2:end-1] .- V̄y[1:end-1,2:end-1])./Δx)
    Exyv      .= 0.5.*((Vx[:,2:end] .- Vx[:,1:end-1])./Δy .+ (Vy[2:end,:] .- Vy[1:end-1,:])./Δx)
    # Face velocities of the centroid grid and local implicit upwind rate Σ|V_face|/Δ
    Vxf, Vyf = Vx[:,2:end-1], Vy[2:end-1,:]
    inn(cadv) .= (abs.(Vxf[1:end-1,:]) .+ abs.(Vxf[2:end,:]))./Δx .+ (abs.(Vyf[:,1:end-1]) .+ abs.(Vyf[:,2:end]))./Δy
    # Material derivatives following the solid: (A - A0)/Δt + Vs⋅∇A (implicit upwind, current iterates)
    padded_zg!(Azg, Pt); adv!(inn(advPt), Azg, Vxf, Vyf, Δx, Δy)
    padded_zg!(Azg, Pf); adv!(inn(advPf), Azg, Vxf, Vyf, Δx, Δy)
    dPtdt   .= (Pt .- Pt0) ./ Δt .+ advPt
    dPfdt   .= (Pf .- Pf0) ./ Δt .+ advPf
    # Compaction law (used in the total pressure equation RPt): DΦ/Dt = (Pf-Pt)/ηΦ + (DPf/Dt - DPt/Dt)/KΦ
    dΦdt    .= (Pf .- Pt)./ηΦ  .+ (dPfdt .- dPtdt)./KΦ
    # Porosity: the updated value Φt is a function of the current iterates (and of Φ), also when frozen: the
    # momentum sees ∇V through it (penalty term), and the probed operator must include this response
    if RPt_form == :solid_mass_cons
        # Φ from the compaction law (local); RΦ below then serves as the Pt residual
        # (Φ - Φ0)/Δt + adv(Φ) = dΦdt, with adv(Φ) lagged by one iteration
        Φt .= Φ0 .+ Δt.*(dΦdt .- advΦ); bc_centroids!(Φt)
    else
        Φt .= Φ
    end
    # Porosity from the solid mass balance in conservative form (Schmalholz et al. 2023, eq. A2)
    #   d/dt[ρs (1-Φ)] + ∇⋅[ρs (1-Φ) Vs] = 0, residual scaled by ρs (units 1/time)
    #   upwind face values of the solid mass ρs(1-Φ) (zero-gradient ghosts)
    Ps      .= (Pt .- Φt.*Pf) ./ (1 .- Φt)
    ρs      .= ρs0.*(1 .+ Ps./Ks)
    bc_centroids!(ρs)
    ρsΦ     .= ρs.*(1 .- Φt)
    upwind_flux!(FΦx, FΦy, ρsΦ, Vx, Vy)
    inn(RΦ) .= ( (inn(ρsΦ) .- inn(ρsΦ_old))./Δt
                 .+ (FΦx[2:end,:] .- FΦx[1:end-1,:])./Δx
                 .+ (FΦy[:,2:end] .- FΦy[:,1:end-1])./Δy ) ./ inn(ρs)
    # Porosity update (except :solid_mass_cons, where Φ comes from the compaction law)
    # Jacobi step: -∂RΦ/∂Φ ≈ 1/Δt + outflow rate -> dτ_Φ = θΦ/(1/Δt + cadv) (= θΦ Δt without advection)
    if RPt_form != :solid_mass_cons
        inn(dτΦ) .= θΦ ./ (1/Δt .+ inn(cadv))
        Φt  .+= dτΦ .* RΦ
        bc_centroids!(Φt)
        padded_zg!(Azg, Φt); adv!(inn(advΦ), Azg, Vxf, Vyf, Δx, Δy)
    end
    if !frozen
        Φ .= Φt
        RPt_form == :solid_mass_cons && (padded_zg!(Azg, Φ); adv!(inn(advΦ), Azg, Vxf, Vyf, Δx, Δy))  # lagged adv(Φ)
    end
    # Solid pressure and its material derivative; total pressure residual (Φt: the updated porosity)
    Ps      .= (Pt .- Φt.*Pf) ./ (1 .- Φt)
    bc_centroids!(Ps)
    adv!(inn(advPs), Ps, Vxf, Vyf, Δx, Δy)
    dPsdt   .= (Ps .- Ps0) ./ Δt .+ advPs
    # Total pressure residual. Sign and 1/(1-Φ) scaling: all forms ~ -∇V, as required by the PH update
    # Pt += γ RPt, by γ_phy and by RPf = RPf_cons - (1-Φ) RPt (without them, the compaction form diverges)
    #   :compaction      -> compaction law with the conservative porosity: -[(Φ-Φ0)/Δt - dΦdt]/(1-Φ) (consistent with RΦ)
    #   :solid_mass      -> non-conservative solid mass balance + compaction law: -(∇V + dPs/dt/Ks - dΦdt/(1-Φ))
    #   :solid_mass_cons -> conservative solid mass balance -RΦ/(1-Φ); Φ then from the compaction law Φ = Φ0 + Δt dΦdt
    #                       (same discrete equations as :compaction, roles of RΦ and the compaction law swapped)
    #   :drained         -> drained-bulk-modulus form: -(∇V + (dPt/dt - α dPf/dt)/Kd + (Pt-Pf)/((1-Φ)ηΦ)), with
    #                       1/Kd = (1/Ks + 1/KΦ)/(1-Φ), α = 1 - Kd/Ks = (Ks + Φ KΦ)/(Ks + KΦ) (:solid_mass with Φ frozen in d/dt)
    if RPt_form == :compaction
        inn(RPt) .= .-((inn(Φt) .- inn(Φ0))./Δt .+ inn(advΦ) .- inn(dΦdt))./(1 .- inn(Φt))
    elseif RPt_form == :solid_mass_cons
        inn(RPt) .= .-inn(RΦ)./(1 .- inn(Φt))
    elseif RPt_form == :drained
        # 1/Kd and α/Kd coded directly: finite for Ks = KΦ = Inf (viscous end-member, α = Inf/Inf)
        inn(RPt) .= .-(inn(∇Vc) .+ ((1/Ks + 1/KΦ).*inn(dPtdt) .- (inn(Φt)./Ks .+ 1/KΦ).*inn(dPfdt))./(1 .- inn(Φt))
                       .+ (inn(Pt) .- inn(Pf))./((1 .- inn(Φt)).*ηΦ))
    else
        inn(RPt) .= .-(inn(∇Vc) .+ inn(dPsdt)./Ks .- inn(dΦdt) ./ (1 .- inn(Φt)))
    end
    # Visco-elastic deviatoric stress with advected history: Dτ/Dt = (τ - τ0)/Δt + Vs⋅∇τ
    #   τ = 2ηve (ε̇ + (τ0 - Δt Vs⋅∇τ)/(2 G Δt)), Vs⋅∇τ from the previous iterate (lagged, implicit at convergence)
    #   centroids: faces Vx[:,2:end-1], Vy[2:end-1,:]; vertices: faces V̄x (ncx+2, ncy+1), V̄y (ncx+1, ncy+2)
    if !frozen
        padded_zg!(Azg, Txxc);           adv!(inn(advTxx),  Azg, Vxf, Vyf, Δx, Δy)
        padded_zg!(Azg, Tyyc);           adv!(inn(advTyy),  Azg, Vxf, Vyf, Δx, Δy)
        padded_zg!(Azg, Txyc);           adv!(inn(advTxyc), Azg, Vxf, Vyf, Δx, Δy)
        padded_vertex_zg!(Tv_pad, Txyv); adv!(advTxyv, Tv_pad, V̄x, V̄y, Δx, Δy)
    end
    Txxc    .= 2.0.*ηc.*(Exxc .+ (Txx0c .- Δt.*advTxx )./(2.0.*ηec))
    Tyyc    .= 2.0.*ηc.*(Eyyc .+ (Tyy0c .- Δt.*advTyy )./(2.0.*ηec))
    Txyc    .= 2.0.*ηc.*(Exyc .+ (Txy0c .- Δt.*advTxyc)./(2.0.*ηec))
    Tzzc    .= .-(Txxc .+ Tyyc)
    Txyv    .= 2.0.*ηv.*(Exyv .+ (Txy0v .- Δt.*advTxyv)./(2.0.*ηev))
    # Powell-Hestenes pressure: Pt + γ RPt, i.e. the pressure after the next PH update (ghost RPt = 0)
    Pt_PH   .= Pt .+ γ_eff .* RPt
    # Momentum residuals with Pt_PH
    RVx     .= .-(Pt_PH[3:end-1,2:end-1] .- Pt_PH[2:end-2,2:end-1])./Δx .+ (Txxc[3:end-1,2:end-1] .- Txxc[2:end-2,2:end-1])./Δx .+ (Txyv[2:end-1,2:end] .- Txyv[2:end-1,1:end-1])./Δy
    RVy     .= .-(Pt_PH[2:end-1,3:end-1] .- Pt_PH[2:end-1,2:end-2])./Δy .+ (Tyyc[2:end-1,3:end-1] .- Tyyc[2:end-1,2:end-2])./Δy .+ (Txyv[2:end,2:end-1] .- Txyv[1:end-1,2:end-1])./Δx
    # Total mass balance in conservative form (Schmalholz et al. 2023, eq. A2)
    #   dρt/dt + ∇⋅[ρf qD + ρt Vs] = 0,  ρt = (1-Φ)ρs + Φρf, residual scaled by ρf (units 1/time)
    ρf      .= ρf0.*(1 .+ Pf./Kf)                 # uses Pf ghost cells: ρf(Pf = 0) on the boundary faces
    ρs      .= ρs0.*(1 .+ Ps./Ks)                 # ρs(Ps), consistent with RΦ and ρt_old
    ρt      .= (1 .- Φt).*ρs .+ Φt.*ρf
    bc_centroids!(ρf)
    bc_centroids!(ρt)
    # Darcy part: centred ρf on the faces (diffusive); advective part: upwind ρt Vs (same operator as RΦ)
    ρf_x    .= av_xa(ρf[:,2:end-1]); ρf_y .= av_ya(ρf[2:end-1,:])
    upwind_flux!(ρt_x, ρt_y, ρt, Vx, Vy)          # ρt_x, ρt_y now hold the fluxes ρt_up Vs
    Qfx     .= ρf_x.*qDx .+ ρt_x
    Qfy     .= ρf_y.*qDy .+ ρt_y
    inn(RPf_cons) .= ( (inn(ρt) .- inn(ρt_old))./Δt .+ (Qfx[2:end,:] .- Qfx[1:end-1,:])./Δx .+ (Qfy[:,2:end] .- Qfy[:,1:end-1])./Δy ) ./ inn(ρf)
    # DR residual for Pf: subtract (1-Φ)*RPt (row combination/preconditioning only).
    # RPt -> 0 at PH convergence, so the converged Pf satisfies RPf_cons = 0
    if RPt_form == :solid_mass_cons
        # Φ depends on Pf (compaction law): subtract the solid MASS (fluid mass balance), not the solid volume,
        # otherwise ∂RPf_cons/∂Φ ~ (ρs-ρf)/(ρf Δt) flips the sign of the Pf diagonal
        RPf .= .-inn(RPf_cons) .+ (inn(ρs)./inn(ρf)).*inn(RΦ)
    else
        RPf .= .-inn(RPf_cons) .- (1 .- inn(Φt)).*inn(RPt)
    end
    return nothing
end

# DynamicRelaxationTools interface: one block per call, local states frozen
Residual_V_DR!(R, X, A, p)  = Residual_PVE!(R[1], R[2], A.W.RPf, parent(X[1]), parent(X[2]), A.Pf, A, p; frozen=true)
Residual_Pf_DR!(R, x, A, p) = Residual_PVE!(A.W.RVx, A.W.RVy, R, A.Vx, A.Vy, parent(x), A, p; frozen=true)

# Diagonal preconditioner and λmax of D⁻¹A at the current state (warm Lanczos start from the previous Ritz vector)
function preconditioner_and_λmax!(ws, lw, res!, X, Rw, A, p; h, v0=nothing, k=20, kwarm=5)
    pc = diagonal_preconditioner!(ws, res!, Rw, X, A, p; base=:current, h)
    l  = v0 === nothing ?
         λmax_lanczos!(lw, res!, Rw, X, A, p; D=pc.D, k,        h, base=:current, bound=:ritz) :
         λmax_lanczos!(lw, res!, Rw, X, A, p; D=pc.D, k=kwarm, h, base=:current, bound=:sharp, v0)
    return pc.P, l.λmax, l.u
end
# FSAI preconditioner (DynamicRelaxationTools) and λmax of G A Gᵀ at the current state
function fsai_preconditioner_and_λmax!(Mf, lw, res!, X, Rw, A, p; h, v0=nothing, k=20, kwarm=5)
    fsai_preconditioner!(Mf, res!, Rw, X, A, p; base=:current, h)
    l = v0 === nothing ?
        λmax_lanczos!(lw, res!, Rw, X, A, p; M=Mf, k,        h, base=:current, bound=:ritz) :
        λmax_lanczos!(lw, res!, Rw, X, A, p; M=Mf, k=kwarm, h, base=:current, bound=:sharp, v0)
    return Mf, l.λmax, l.u
end

# Visualisation
function plot_PVE(xc, yc, Pt, Pf, Φ, τIIc, time_evo, probes, err_evo, ϵ, ncx; ref=nothing)
    fig = Figure(size=(1500, 1100))
    fields = ((1,1,L"$P_f$",  inn(Pf)), (1,2,L"$P_t - P_f$", inn(Pt).-inn(Pf)), (1,3,L"$\tau_{II}$", inn(τIIc)),
              (2,1,L"$P_t$",  inn(Pt)), (2,2,L"$\Phi$",  inn(Φ)))
    for (r, c, ttl, A) in fields
        ax = Axis(fig[r, c], title=ttl, xlabel=L"$x$", ylabel=L"$y$", aspect=DataAspect())
        hm = heatmap!(ax, xc, yc, A, colormap=:inferno)
        Colorbar(fig[r, c][1, 2], hm)
    end
    ax  = Axis(fig[2, 3], title="Convergence (last step)", xlabel=L"DR iterations / $n_x$", ylabel=L"$\log_{10}$ error")
    lines!(ax, err_evo.it/ncx, log10.(err_evo.err))
    hlines!(ax, log10(ϵ), color=:black, linestyle=:dash)
    for (c, ttl, keys, labs, cols) in ((1, "Deviatoric stress (RMS)", (:τII,), (L"$\tau_{II}$",), (:black,)),
                                       (2, "Total and fluid pressure (RMS)", (:Pt, :Pf), (L"$P_t$", L"$P_f$"), (:green, :blue)),
                                       (3, "Effective pressure (RMS)", (:Peff,), (L"$P_t - P_f$",), (:green,)))
        ax = Axis(fig[3, c], title=ttl, xlabel=L"$t$")
        for (k, lab, col) in zip(keys, labs, cols)
            lines!(ax, time_evo, probes[k], color=col, linewidth=2, label=lab)
            ref !== nothing && hlines!(ax, ref[k], color=col, linestyle=:dot, label="reference")
        end
        axislegend(ax, position=:rb)
    end
    return fig
end

# 2D two-phase routine. Resolution: ncx = ncy = 50n (n = 4: 200² cells as in the manuscript)
@views function Stokes2D(n; nt=120, elastic=true, ϵ=1e-5, RPt_form=:compaction, c_factV=0.99, c_factPf=0.99, 𝐶V=0.99, 𝐶Pf=0.7,
                         nout=50, kwarm=5, ph_inner=:balanced, σ_inner=0.3, rel_drop=1e-3, γfact=10.0,
                         precond=:jacobi, show=true, nviz=10)
    precond in (:jacobi, :fsai) || throw(ArgumentError("precond: :jacobi or :fsai"))
    RPt_form in (:compaction, :solid_mass, :solid_mass_cons, :drained) || throw(ArgumentError("RPt_form"))
    # Physics (dimensionless, manuscript Table: Ref. model PVE)
    Lx, Ly   = 1.0, 1.0               # domain size
    Ω_r      = 0.1                    # inclusion radius / domain size
    Ω_l      = 0.15                   # compaction length / inclusion radius
    Ωη       = 1e2                    # pore viscosity / matrix shear viscosity
    De       = 5e-4                   # Deborah number ηs_mat ε̇_BG / G
    radi     = Ω_r*Lx                 # inclusion radius
    l_c      = Ω_l*radi               # compaction length (sets the reference permeability)
    ηs0      = 1.0                    # matrix shear viscosity
    ηi       = 1e-1                   # inclusion shear viscosity (Ωηi = 0.1, as in StagFDTools Reference_VE_v2.jl)
    ηΦ       = Ωη*ηs0                 # pore (bulk) viscosity, both materials
    εbg      = 1.0                    # background strain-rate (horizontal extension)
    G0       = ηs0/(εbg*De)           # shear modulus, matrix and inclusion (2e3)
    Ks       = 1.1e4                  # bulk modulus of the solid
    Kf       = 1.0e4                  # bulk modulus of the fluid
    KΦ       = 0.9e4                  # pore bulk modulus
    if !elastic                       # poro-viscous end-member
        G0 = Ks = Kf = KΦ = Inf
    end
    Φi       = 1e-2                   # initial (reference) porosity
    n_KC     = 3                      # Kozeny-Carman exponent
    ρf0      = 1.0                    # reference fluid density (at P = 0)
    ρs0      = 3.0                    # reference solid density (at P = 0)
    Δt       = 2.5e-4                 # time step
    # Numerics
    ncx, ncy = 50*n, 50*n             # numerical grid resolution
    iterMax  = 100000                 # max number of DR iterations per PH iteration
    Φ_rel    = 0.1                    # relaxation of the permeability update (in log space)
    θΦ       = 1.0                    # porosity PT step dτ_Φ = θΦ*Δt (Schmalholz et al. 2023, eq. A3)
    # Preprocessing
    Δx, Δy   = Lx/ncx, Ly/ncy
    # Centroid arrays: (ncx+2, ncy+2), one layer of ghost cells
    cen()    = zeros(ncx+2, ncy+2)
    Φ, Φ0, Φt = fill(Φi, ncx+2, ncy+2), fill(Φi, ncx+2, ncy+2), fill(Φi, ncx+2, ncy+2)
    Pt, Pt0, Pf, Pf0, Ps, Ps0 = cen(), cen(), cen(), cen(), cen(), cen()
    dPtdt, dPfdt, dPsdt, dΦdt, ∇Vc = cen(), cen(), cen(), cen(), cen()
    ρs, ρf, ρt, ρsΦ_old, ρt_old    = fill(ρs0, ncx+2, ncy+2), fill(ρf0, ncx+2, ncy+2), cen(), cen(), cen()
    Exxc, Eyyc, Exyc               = cen(), cen(), cen()
    Txxc, Tyyc, Tzzc, Txyc, τIIc   = cen(), cen(), cen(), cen(), cen()
    Txx0c, Tyy0c, Txy0c            = cen(), cen(), cen()
    RΦ, RPt, RPf_cons, Pt_PH       = cen(), cen(), cen(), cen()
    ηc, ηvc, ηec, γ_eff, γ_phy     = cen(), cen(), cen(), cen(), cen()
    # Advection: upwind terms Vs⋅∇A, zero-gradient scratch, solid mass, local advective rate, Φ pseudo-step
    advPt, advPf, advPs, advΦ      = cen(), cen(), cen(), cen()
    advTxx, advTyy, advTxyc        = cen(), cen(), cen()
    Azg, ρsΦ, cadv, dτΦ            = cen(), cen(), cen(), cen()
    advTxyv  = zeros(ncx+1, ncy+1)
    Tv_pad   = zeros(ncx+3, ncy+3)
    # Face arrays
    x_face() = zeros(ncx+1, ncy); y_face() = zeros(ncx, ncy+1)
    ρf_x, ρf_y, ρt_x, ρt_y         = x_face(), y_face(), x_face(), y_face()
    Φ_fx, Φ_fy, FΦx, FΦy, Qfx, Qfy = x_face(), y_face(), x_face(), y_face(), x_face(), y_face()
    qDx, qDy, kηf_x, kηf_y         = x_face(), y_face(), x_face(), y_face()
    # Vertex arrays
    ηv, ηvv, ηev, Exyv, Txyv, Txy0v = (zeros(ncx+1, ncy+1) for _ in 1:6)
    # Velocities (with ghosts) and their interpolants
    Vx, V̄y   = zeros(ncx+1, ncy+2), zeros(ncx+1, ncy+2)
    Vy, V̄x   = zeros(ncx+2, ncy+1), zeros(ncx+2, ncy+1)
    # DR unknowns: Vx[2:end-1,2:end-1] (ncx-1,ncy), Vy[2:end-1,2:end-1] (ncx,ncy-1), Pf[2:end-1,2:end-1] (ncx,ncy)
    RVx, RVx0, ∂Vx∂τ = (zeros(ncx-1, ncy) for _ in 1:3)
    RVy, RVy0, ∂Vy∂τ = (zeros(ncx, ncy-1) for _ in 1:3)
    RPf, RPf0, ∂Pf∂τ = (zeros(ncx, ncy)   for _ in 1:3)
    dVx, dVy         = zeros(ncx-1, ncy), zeros(ncx, ncy-1)   # true momentum residuals (without the PH term)
    # Coordinates: centroids incl. ghosts (xce, yce), interior centroids (xc, yc), vertices (xv, yv)
    xce, yce = LinRange(-Lx/2-Δx/2, Lx/2+Δx/2, ncx+2), LinRange(-Ly/2-Δy/2, Ly/2+Δy/2, ncy+2)
    xc, yc   = LinRange(-Lx/2+Δx/2, Lx/2-Δx/2, ncx), LinRange(-Ly/2+Δy/2, Ly/2-Δy/2, ncy)
    xv, yv   = LinRange(-Lx/2, Lx/2, ncx+1), LinRange(-Ly/2, Ly/2, ncy+1)
    # Material properties: viscosity and elastic viscosity G*Δt
    inclusion!(ηvc, ηvv, ηs0,  ηi,   radi, xv, yv, xce, yce)
    inclusion!(ηec, ηev, G0*Δt, G0*Δt, radi, xv, yv, xce, yce)
    ηc .= 1 ./ (1 ./ηec .+ 1 ./ηvc)   # visco-elastic viscosity
    ηv .= 1 ./ (1 ./ηev .+ 1 ./ηvv)
    # Powell-Hestenes penalty: γ = min(γ_phy, f max(ηve, median ηve)), γ_phy the inverse volumetric compliance of the
    # RPt equation, with the rate 1/Δt augmented by the (bounding) implicit upwind rate Σ|V|/Δ, V ~ εbg L/2
    c_t    = 1/Δt + εbg*max(Lx, Ly)/2*(2/Δx + 2/Δy)
    γ_phy .= 1 ./ ( (1/ηΦ + c_t/KΦ)./(1 .- Φ) .+ c_t ./((1 .- Φ).*Ks) )
    ph_penalty!(inn(γ_eff), inn(ηc); f=γfact, γ_phy=inn(γ_phy)); bc_centroids!(γ_eff)
    # Permeability from compaction length, porosity dependent (Kozeny-Carman)
    k_ηf0    = l_c^2 / (ηΦ + 4/3*ηs0)
    kηf_x   .= k_ηf0
    kηf_y   .= k_ηf0
    # Fields and parameters needed by the residual functions
    W  = (; RVx=zeros(ncx-1,ncy), RVy=zeros(ncx,ncy-1), RPf=zeros(ncx,ncy))  # work arrays
    A  = (; Vx, Vy, Pt, Pt0, Pf, Pf0, Φ, Φ0, Φt, Ps, Ps0, dPtdt, dPfdt, dPsdt, dΦdt, ∇Vc, ρs, ρf, ρt, ρsΦ, ρsΦ_old, ρt_old,
            Exxc, Eyyc, Exyc, Exyv, Txxc, Tyyc, Tzzc, Txyc, Txyv, Txx0c, Tyy0c, Txy0c, Txy0v, RΦ, RPt, RPf_cons, Pt_PH,
            ηc, ηv, ηec, ηev, γ_eff, advPt, advPf, advPs, advΦ, advTxx, advTyy, advTxyc, advTxyv, Azg, Tv_pad, cadv, dτΦ,
            V̄x, V̄y, Φ_fx, Φ_fy, FΦx, FΦy, ρf_x, ρf_y, ρt_x, ρt_y, Qfx, Qfy, qDx, qDy, kηf_x, kηf_y, W)
    pr = (; Δx, Δy, Δt, εbg, xv, yv, Ks, Kf, KΦ, ηΦ, ρs0, ρf0, Φi, n_KC, k_ηf0, Φ_rel, θΦ, RPt_form)
    # DR blocks: unknowns, work residuals, workspaces of the probing and of Lanczos
    XV, XPf  = (Vx[2:end-1,2:end-1], Vy[2:end-1,2:end-1]), inn(Pf)
    RwV, RwPf = (zeros(ncx-1,ncy), zeros(ncx,ncy-1)), zeros(ncx,ncy)
    wsV, wsPf = ProbeWorkspace(RwV, XV; rowsums=false), ProbeWorkspace(RwPf, XPf; rowsums=false)
    lwV, lwPf = LanczosWorkspace(RwV, XV; k=20), LanczosWorkspace(RwPf, XPf; k=20)
    MfV, MfPf = precond === :fsai ? (FSAIPreconditioner(RwV, XV), FSAIPreconditioner(RwPf, XPf)) : (nothing, nothing)
    hV, hPf   = 1e-6*εbg*Lx, 1e-6*ηs0*εbg   # perturbation of the probing (linearisation at the current state)
    PV = PPf = nothing; vV = vPf = nothing; λmaxV = λmaxPf = 0.0
    # DR parameters, one set per block; inexact PH
    drV  = DRParams(; c_fact=c_factV,  𝐶=𝐶V,  nout)
    drPf = DRParams(; c_fact=c_factPf, 𝐶=𝐶Pf, nout)
    ph   = PHControl(; mode=ph_inner, σ=σ_inner, rel_drop)
    # Initial condition: background pure shear everywhere (a zero interior velocity gives huge divergences
    # in the boundary cells, which drive the porosity negative in the first PT iterations at 200²); zero pressures
    Vx .=   εbg.*xv .+    0*yce'
    Vy .=     0*xce .- εbg.*yv'
    # Stopping: RMS residuals / physical scale, independent of the initial guess (relative errors fail when the
    # initial residuals are ~0, e.g. ∇V = 0 for the pure shear guess); ϵ*sc.err is the error
    scV      = ηs0*εbg/Lx         # momentum: stress / length
    scM      = εbg                # mass balances, RPt, RΦ: 1/time
    sc_g     = StoppingCriterion(; atol=ϵ, measures=:abs, scale=(scV, scV, scM, scM, scM))  # global: (Vx, Vy, Pt, Pf, Φ)
    sc_dr    = StoppingCriterion(; atol=ϵ, measures=:abs, scale=scV)                        # DR solve: V with Pt_PH
    # Probes (RMS over the physical cells)
    probes   = (τII=Float64[], Pt=Float64[], Pf=Float64[], Peff=Float64[], Rcomp=Float64[], RΦ=Float64[])
    time_evo = Float64[]
    err_evo  = (it=Float64[], err=Float64[])
    ref      = (τII=1.98, Pt=0.39, Pf=0.345, Peff=0.103)
    iter, nPH_tot, t_solve = 0, 0, 0.0
    # Time loop
    for it=1:nt
        Pt0 .= Pt; Pf0 .= Pf; Φ0 .= Φ; Ps0 .= Ps
        Txx0c .= Txxc; Tyy0c .= Tyyc; Txy0c .= Txyc; Txy0v .= Txyv
        # Old-time-step masses for the conservative solid and total mass balances
        ρsΦ_old .= (1 .- Φ0).*ρs0.*(1 .+ Ps0./Ks)                       # solid (immobile) mass
        ρt_old  .= ρsΦ_old .+ Φ0.*ρf0.*(1 .+ Pf0./Kf)                   # total mass
        # Preconditioners and maximum eigenvalues of both blocks, at the state of the step start
        t_pc = @elapsed if precond === :jacobi
            PV,  λmaxV,  vV  = preconditioner_and_λmax!(wsV,  lwV,  Residual_V_DR!,  XV,  RwV,  A, pr; h=hV,  v0=vV,  kwarm)
            PPf, λmaxPf, vPf = preconditioner_and_λmax!(wsPf, lwPf, Residual_Pf_DR!, XPf, RwPf, A, pr; h=hPf, v0=vPf, kwarm)
        else
            PV,  λmaxV,  vV  = fsai_preconditioner_and_λmax!(MfV,  lwV,  Residual_V_DR!,  XV,  RwV,  A, pr; h=hV,  v0=vV,  kwarm)
            PPf, λmaxPf, vPf = fsai_preconditioner_and_λmax!(MfPf, lwPf, Residual_Pf_DR!, XPf, RwPf, A, pr; h=hPf, v0=vPf, kwarm)
        end
        set_λmax!(drV,  λmaxV )
        set_λmax!(drPf, λmaxPf)
        # Iteration loop
        iter0 = iter; err_glob = 1.0; ePt = 1.0
        empty!(err_evo.it); empty!(err_evo.err)
        t_step = @elapsed for itPH = 1:50
            err_glob < ϵ && break
            nPH_tot += 1
            # Set tolerance of the DR solve
            ph_begin!(ph, err_glob, ePt, ϵ)
            err_PT = err_glob
            itPT   = 0
            while (!ph.converged && err_glob>ϵ && itPT<=iterMax)
                iter += 1
                itPT += 1
                # Residuals
                Residual_PVE!(RVx, RVy, RPf, Vx, Vy, Pf, A, pr)
                if precond === :jacobi
                    PCx, PCy = PV
                    # λmin update
                    update_dr_parameters!(drV,  (RVx, RVy), (RVx0, RVy0), (∂Vx∂τ, ∂Vy∂τ), PV,  iter)
                    update_dr_parameters!(drPf, RPf,        RPf0,         ∂Pf∂τ,          PPf, iter)
                    # Damping-pongs + preconditioning
                    ∂Vx∂τ .= drV.β .*∂Vx∂τ .+ RVx./PCx
                    ∂Vy∂τ .= drV.β .*∂Vy∂τ .+ RVy./PCy
                    ∂Pf∂τ .= drPf.β.*∂Pf∂τ .+ RPf./PPf
                    # PT updates
                    Vx[2:end-1,2:end-1] .+= drV.α .*∂Vx∂τ
                    Vy[2:end-1,2:end-1] .+= drV.α .*∂Vy∂τ
                    inn(Pf)             .+= drPf.α.*∂Pf∂τ
                else
                    update_dr_parameters!(drV,  (RVx, RVy), (RVx0, RVy0), (∂Vx∂τ, ∂Vy∂τ), MfV,  iter)
                    update_dr_parameters!(drPf, RPf,        RPf0,         ∂Pf∂τ,          MfPf, iter)
                    dr_update!(XV,  (∂Vx∂τ, ∂Vy∂τ), (RVx, RVy), MfV,  drV)
                    dr_update!(XPf, ∂Pf∂τ,          RPf,        MfPf, drPf)
                end
                # Residual check
                if itPT==1 || mod(iter, nout)==0
                    # True momentum residuals: RV - ∇(Pt_PH - Pt)
                    dVx .= RVx .+ ((Pt_PH[3:end-1,2:end-1] .- Pt[3:end-1,2:end-1]) .- (Pt_PH[2:end-2,2:end-1] .- Pt[2:end-2,2:end-1]))./Δx
                    dVy .= RVy .+ ((Pt_PH[2:end-1,3:end-1] .- Pt[2:end-1,3:end-1]) .- (Pt_PH[2:end-1,2:end-2] .- Pt[2:end-1,2:end-2]))./Δy
                    # Error of the DR solve (velocity with Pt_PH) and global error
                    err_PT   = ϵ*residual_error!(sc_dr, (RVx, RVy))
                    err_glob = ϵ*residual_error!(sc_g,  (dVx, dVy, inn(RPt), inn(RPf_cons), inn(RΦ)))
                    ePt      = sc_g.abs[3]
                    # Inexact PH: stop the DR solve? (V and Pf residuals both jump at the PH update)
                    ph_check!(ph, err_PT, (hypot(norm(RVx), norm(RVy)), norm(RPf)),
                              ph.balanced ? (penalty_jump_norm(inn(γ_eff).*inn(RPt), Δx, Δy),
                                             norm((1 .- inn(Φ)).*inn(γ_eff).*inn(RPt)./inn(γ_phy))) : (0.0, 0.0))
                    push!(err_evo.it, iter - iter0); push!(err_evo.err, err_glob)
                end
            end
            # Powell-Hestenes update (ghost RPt = 0)
            Pt .+= γ_eff.*RPt
            bc_centroids!(Pt)
            invalidate!(drV); invalidate!(drPf)
        end
        t_solve += t_pc + t_step
        # Post-processing
        bc_Pf!(Pf)
        τIIc .= sqrt.(0.5 .* (Txxc.^2 .+ Tyyc.^2 .+ Tzzc.^2 .+ 2.0 .* Txyc.^2))
        push!(time_evo, it*Δt)
        push!(probes.τII,  rms(inn(τIIc)))
        push!(probes.Pt,   rms(inn(Pt)))
        push!(probes.Pf,   rms(inn(Pf)))
        push!(probes.Peff, rms(inn(Pt) .- inn(Pf)))
        # Consistency diagnostics at convergence (scaled like the other mass residuals, by εbg):
        #   discrete compaction law  (Φ-Φ0)/Δt + adv(Φ) - dΦdt  (exact for :compaction, :solid_mass_cons)
        #   conservative solid mass balance RΦ                    (exact for all forms)
        padded_zg!(Azg, Φ); adv!(inn(advΦ), Azg, Vx[:,2:end-1], Vy[2:end-1,:], Δx, Δy)
        push!(probes.Rcomp, rms((inn(Φ) .- inn(Φ0))./Δt .+ inn(advΦ) .- inn(dΦdt))/scM)
        push!(probes.RΦ,    rms(inn(RΦ))/scM)
        @printf("Step %04d, t = %.4e: %d DR its (%.1f per nx), λmax = (%1.3e, %1.3e), err = %1.3e, %.2f s --- RMS: τII = %.4f, Pt = %.4f, Pf = %.4f, Peff = %.4f\n",
                it, time_evo[end], iter-iter0, (iter-iter0)/ncx, λmaxV, λmaxPf, err_glob, t_step, probes.τII[end], probes.Pt[end], probes.Pf[end], probes.Peff[end])
        if show && (mod(it, nviz) == 0 || it == nt)
            fig = plot_PVE(xc, yc, Pt, Pf, Φ, τIIc, time_evo, probes, err_evo, ϵ, ncx; ref)
            isinteractive() && display(fig)
            save(joinpath(@__DIR__, "..", "img", "TwoPhasesMechanics2D_PVE_Inclusion.png"), fig, px_per_unit=2)
        end
    end
    @printf("%s: %d DR iterations (%.1f per nx), %d PH iterations, solve %.2f s (%.2f μs/iteration)\n",
            precond, iter, iter/ncx, nPH_tot, t_solve, 1e6*t_solve/iter)
    return (; nDR=iter, nPH=nPH_tot, ncx, t_solve, time=time_evo, probes,
              xc, yc, Pt=Array(inn(Pt)), Pf=Array(inn(Pf)), Φ=Array(inn(Φ)), τII=Array(inn(τIIc)))
end

# Reference PVE model of the manuscript: 200² cells (n = 4), 120 steps of Δt = 2.5e-4 (t = 0.03)
Stokes2D(1; nt=120)
# Poro-viscous end-member (dotted lines in the manuscript figure):
# Stokes2D(4; nt=1, elastic=false)
