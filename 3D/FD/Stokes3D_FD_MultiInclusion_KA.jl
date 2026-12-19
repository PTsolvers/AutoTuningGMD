# 3D Stokes, 50 spherical inclusions (viscosity contrast 10⁴), pure shear, stress-free top: Powell-Hestenes + dynamic
# relaxation. KernelAbstractions port of Stokes3D_FD_MultiInclusion_{CPU,GPU}_v2.jl (same staggered discretisation and
# boundary conditions), with the solver of DynamicRelaxationTools:
#   precond = :jacobi  diagonal by probing, λmax by Lanczos, λ-based damping (the solver of the article)
#   precond = :bpx     BPX (Bramble-Pasciak-Xu) additive multilevel preconditioner, AR-DR
#   precond = :vcycle  multiplicative V-cycle, AR-DR
#     multilevel options: smoother = :jacobi | :star (edge stars) | :chebyshev | :chebyshev_star (V-cycle only),
#                         transfer = :linear | :flux (flux-preserving, robust in γ/η with the star smoothers)
#   precond = :edgestar    star patches around the grid edges (4×4 blocks, additive Schwarz), AR-DR
#   precond = :vertexstar  star patches around the grid vertices (12×12 blocks), AR-DR
# The multilevel preconditioners use rediscretised coarse levels: the same residual on grids nc/2, nc/4, ... with the
# viscosity of the inclusions averaged over each (coarse) vertex control volume.
# Phases: the original scripts use JustPIC particles only to set the initial phases; here the phase fractions of each
# vertex control volume come from ns³ sample points (no particles), then the same harmonic (vertices) and arithmetic
# (centres, edges) averages as the original.
# Backends: CPU (Float64 or Float32), Metal (Float32: no Float64 on Apple GPUs), CUDA, ... any KernelAbstractions backend.
# Float32 limits the attainable relative residual (≈ eps·nc² times the viscosity contrast effect): use ϵ ≳ 1e-3 there,
# with defect correction (dc = true, the Float32 default): DR on the correction δ of each PH iteration, u += δ after.
#
# Usage: [SMOOTHER=star TRANSFER=flux] julia -t auto --project=../.. Stokes3D_FD_MultiInclusion_KA.jl [cpu|cpu32|metal|cuda] nc precond...
#        e.g.  julia -t 8 --project=../.. Stokes3D_FD_MultiInclusion_KA.jl cpu 64 jacobi bpx vcycle
#        (Metal or CUDA must be installed in the active environment; tolerance: EPS=1e-4 julia ...)
using KernelAbstractions, DynamicRelaxationTools, LinearAlgebra, Printf, Statistics
const KA = KernelAbstractions

############################################## GEOMETRY ##############################################

# 50 spheres (x, y, z, radius, phase) of the original scripts; phases: 1 matrix, 2 weak, 3 strong
const XC = (0.333, 0.153, 0.079, -0.217, 0.328, -0.337, -0.152, -0.039, -0.463, 0.280, -0.209, 0.302, -0.159, -0.356, -0.047, -0.289, -0.482, -0.145, 0.440, -0.471, 0.091, -0.402, -0.198, -0.114, -0.332, 0.337, 0.326, 0.148, -0.144, -0.394, 0.293, -0.479, 0.478, -0.495, -0.064, -0.474, -0.227, 0.323, -0.293, -0.364, 0.298, 0.462, -0.084, -0.381, -0.123, 0.477, -0.430, -0.134, 0.353, 0.218)
const YC = (0.123, -0.427, -0.367, -0.020, -0.128, 0.244, -0.347, 0.359, 0.289, 0.260, 0.470, -0.241, -0.379, -0.048, -0.326, -0.273, 0.327, -0.190, 0.226, 0.265, -0.407, 0.069, -0.122, 0.403, -0.051, -0.037, 0.296, 0.138, -0.041, -0.197, -0.456, -0.123, -0.103, 0.189, 0.386, 0.403, 0.025, -0.293, -0.331, 0.014, -0.073, -0.020, 0.479, 0.448, 0.103, 0.380, 0.403, -0.081, 0.131, 0.146)
const ZC = (0.436, 0.431, 0.318, 0.319, 0.302, 0.123, -0.493, 0.077, -0.317, -0.373, 0.245, 0.099, 0.434, 0.309, -0.434, 0.458, 0.168, 0.389, -0.178, 0.311, 0.242, -0.425, -0.371, 0.414, 0.374, 0.339, -0.209, 0.047, 0.090, 0.060, -0.114, -0.069, -0.098, -0.309, 0.034, -0.387, 0.456, 0.446, 0.225, 0.270, 0.390, -0.047, -0.000, 0.218, -0.014, 0.386, -0.313, -0.222, -0.090, -0.143)
const RC = (0.134, 0.149, 0.053, 0.030, 0.103, 0.114, 0.045, 0.112, 0.110, 0.131, 0.110, 0.080, 0.009, 0.129, 0.113, 0.083, 0.033, 0.111, 0.054, 0.056, 0.013, 0.137, 0.035, 0.091, 0.014, 0.133, 0.104, 0.086, 0.094, 0.109, 0.026, 0.033, 0.046, 0.086, 0.098, 0.030, 0.048, 0.008, 0.072, 0.096, 0.079, 0.036, 0.133, 0.008, 0.039, 0.082, 0.027, 0.018, 0.095, 0.002)
const PH = (2, 3, 3, 3, 2, 2, 3, 2, 2, 3, 3, 2, 3, 3, 3, 2, 2, 3, 2, 2, 3, 2, 3, 3, 3, 2, 2, 3, 2, 2,
            3, 2, 3, 3, 3, 2, 2, 3, 2, 2, 2, 3, 3, 3, 2, 2, 3, 2, 2, 3)
const η0 = (1e0, 1e-2, 1e2)              # viscosity of the phases

############################################## KERNELS ##############################################

# Vertex viscosity: harmonic average of the phases over the vertex control volume (ns³ samples, clipped to the domain)
@kernel inbounds=true function vertex_viscosity!(ηv, S, ηph, Δ, ns, avg, k0)
    i, j, k = @index(Global, NTuple); k += k0
    T  = eltype(ηv); h = T(0.5)
    x, y, z = -h + (i - 1) * Δ[1], -h + (j - 1) * Δ[2], -h + (k - 1) * Δ[3]
    xl, xh = max(x - Δ[1] / 2, -h), min(x + Δ[1] / 2, h)
    yl, yh = max(y - Δ[2] / 2, -h), min(y + Δ[2] / 2, h)
    zl, zh = max(z - Δ[3] / 2, -h), min(z + Δ[3] / 2, h)
    c2, c3 = zero(T), zero(T)
    for a in 1:ns, b in 1:ns, c in 1:ns
        xs = xl + (T(a) - h) / ns * (xh - xl)
        ys = yl + (T(b) - h) / ns * (yh - yl)
        zs = zl + (T(c) - h) / ns * (zh - zl)
        ph = one(T)
        for s in axes(S, 2)
            dx, dy, dz = xs - S[1, s], ys - S[2, s], zs - S[3, s]
            ph = ifelse(dx * dx + dy * dy + dz * dz < S[4, s] * S[4, s], S[5, s], ph)
        end
        c2 += ifelse(ph == T(2), one(T), zero(T))
        c3 += ifelse(ph == T(3), one(T), zero(T))
    end
    n  = T(ns)^3; c1 = n - c2 - c3
    ηv[i, j, k] = avg == 1 ? (c1 * ηph[1] + c2 * ηph[2] + c3 * ηph[3]) / n :                       # arithmetic
                  avg == 2 ? exp((c1 * log(ηph[1]) + c2 * log(ηph[2]) + c3 * log(ηph[3])) / n) :     # geometric
                             n / (c1 / ηph[1] + c2 / ηph[2] + c3 / ηph[3])                          # harmonic
end

# Centre (8 vertices) and edge (2 vertices) viscosities: arithmetic averages (interp_g2g = 0 of the original)
@kernel inbounds=true function centre_edge_viscosity!(ηc, ηxy, ηxz, ηyz, ηv)
    i, j, k = @index(Global, NTuple)
    T = eltype(ηc)
    if i <= size(ηc, 1) - 2 && j <= size(ηc, 2) - 2 && k <= size(ηc, 3) - 2
        ηc[i+1, j+1, k+1] = T(0.125) * (ηv[i, j, k] + ηv[i+1, j, k] + ηv[i, j+1, k] + ηv[i+1, j+1, k] +
                                        ηv[i, j, k+1] + ηv[i+1, j, k+1] + ηv[i, j+1, k+1] + ηv[i+1, j+1, k+1])
    end
    i <= size(ηxy, 1) && j <= size(ηxy, 2) && k <= size(ηxy, 3) && (ηxy[i, j, k] = T(0.5) * (ηv[i, j, k] + ηv[i, j, k+1]))
    i <= size(ηxz, 1) && j <= size(ηxz, 2) && k <= size(ηxz, 3) && (ηxz[i, j, k] = T(0.5) * (ηv[i, j, k] + ηv[i, j+1, k]))
    i <= size(ηyz, 1) && j <= size(ηyz, 2) && k <= size(ηyz, 3) && (ηyz[i, j, k] = T(0.5) * (ηv[i, j, k] + ηv[i+1, j, k]))
end

# Ghost values (free slip: mirror), one direction at a time as in the original (bc_x!, bc_y!, bc_z!)
@kernel inbounds=true function bc_x!(A)
    j, k = @index(Global, NTuple); n = size(A, 1)
    A[1, j, k] = A[2, j, k]; A[n, j, k] = A[n-1, j, k]
end
@kernel inbounds=true function bc_y!(A)
    i, k = @index(Global, NTuple); n = size(A, 2)
    A[i, 1, k] = A[i, 2, k]; A[i, n, k] = A[i, n-1, k]
end
@kernel inbounds=true function bc_z!(A)
    i, j = @index(Global, NTuple); n = size(A, 3)
    A[i, j, 1] = A[i, j, 2]; A[i, j, n] = A[i, j, n-1]
end

gam(γ::Number, I, J, K) = γ
gam(γ::AbstractArray, I, J, K) = γ[I, J, K]
# Divergence and stresses (ComputeStrainRates! + ComputeStress_SchurComplement! of the original, fused): τ = 2η ε̇ + γ ∇V I
@kernel inbounds=true function stress!(τxx, τyy, τzz, τxy, τxz, τyz, ∇V, Vx, Vy, Vz, ηc, ηxy, ηxz, ηyz, γ, _Δ)
    i, j, k = @index(Global, NTuple)
    T = eltype(τxx); _Δx, _Δy, _Δz = _Δ; t3 = T(1 / 3); two = T(2); h = T(0.5)
    if i <= size(τxx, 1) - 2 && j <= size(τxx, 2) - 2 && k <= size(τxx, 3) - 2
        I, J, K = i + 1, j + 1, k + 1
        dVx = (Vx[I, J, K] - Vx[I-1, J, K]) * _Δx
        dVy = (Vy[I, J, K] - Vy[I, J-1, K]) * _Δy
        dVz = (Vz[I, J, K] - Vz[I, J, K-1]) * _Δz
        div = dVx + dVy + dVz
        ∇V[I, J, K] = div
        η2 = two * ηc[I, J, K]; p = gam(γ, I, J, K) * div
        τxx[I, J, K] = η2 * (dVx - t3 * div) + p
        τyy[I, J, K] = η2 * (dVy - t3 * div) + p
        τzz[I, J, K] = η2 * (dVz - t3 * div) + p
    end
    if i <= size(ηxy, 1) && j <= size(ηxy, 2) && k <= size(ηxy, 3)
        ε = h * ((Vx[i, j+1, k+1] - Vx[i, j, k+1]) * _Δy + (Vy[i+1, j, k+1] - Vy[i, j, k+1]) * _Δx)
        τxy[i, j, k+1] = two * ηxy[i, j, k] * ε
    end
    if i <= size(ηxz, 1) && j <= size(ηxz, 2) && k <= size(ηxz, 3)
        ε = h * ((Vx[i, j+1, k+1] - Vx[i, j+1, k]) * _Δz + (Vz[i+1, j+1, k] - Vz[i, j+1, k]) * _Δx)
        τxz[i, j+1, k] = two * ηxz[i, j, k] * ε
    end
    if i <= size(ηyz, 1) && j <= size(ηyz, 2) && k <= size(ηyz, 3)
        ε = h * ((Vy[i+1, j, k+1] - Vy[i+1, j, k]) * _Δz + (Vz[i+1, j+1, k] - Vz[i+1, j, k]) * _Δy)
        τyz[i+1, j, k] = two * ηyz[i, j, k] * ε
    end
end

# Momentum residuals on the unknowns (ComputeResidualsσyyBC! of the original with σyy = 0 on top, no body force):
#   Rx (nx-1, ny, nz): faces 2:nx; Ry (nx, ny+1, nz): faces 1:ny+1 (1: Dirichlet, R = 0; ny+1: stress-free top,
#   scaled by `top`); Rz (nx, ny, nz-1): faces 2:nz.  R = -(∇·σ): R = A V - b (A symmetric positive definite)
@kernel inbounds=true function momentum!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, _Δ, top)
    i, j, k = @index(Global, NTuple)
    _Δx, _Δy, _Δz = _Δ
    if i <= size(Rx, 1) && j <= size(Rx, 2) && k <= size(Rx, 3)
        I, J, K = i + 1, j + 1, k + 1
        Rx[i, j, k] = -((τxx[I+1, J, K] - τxx[I, J, K] - P[I+1, J, K] + P[I, J, K]) * _Δx +
                        (τxy[I, J, K] - τxy[I, J-1, K]) * _Δy + (τxz[I, J, K] - τxz[I, J, K-1]) * _Δz)
    end
    if i <= size(Ry, 1) && j <= size(Ry, 2) && k <= size(Ry, 3)
        I, J, K = i + 1, j, k + 1
        if J == 1
            Ry[i, j, k] = zero(eltype(Ry))
        else
            σS = τyy[I, J, K] - P[I, J, K]
            σN = J == size(Ry, 2) ? -σS : τyy[I, J+1, K] - P[I, J+1, K]
            r  = -((σN - σS) * _Δy + (τxy[I, J, K] - τxy[I-1, J, K]) * _Δx + (τyz[I, J, K] - τyz[I, J, K-1]) * _Δz)
            Ry[i, j, k] = J == size(Ry, 2) ? top * r : r
        end
    end
    if i <= size(Rz, 1) && j <= size(Rz, 2) && k <= size(Rz, 3)
        I, J, K = i + 1, j + 1, k + 1
        Rz[i, j, k] = -((τzz[I, J, K+1] - τzz[I, J, K] - P[I, J, K+1] + P[I, J, K]) * _Δz +
                        (τxz[I, J, K] - τxz[I-1, J, K]) * _Δx + (τyz[I, J, K] - τyz[I, J-1, K]) * _Δy)
    end
end

const WG3 = (32, 4, 2)                   # GPU workgroups (CPU: default)
const WG2 = (32, 8)
launch(k!, ndrange, args...) = (b = get_backend(args[1]); (b isa CPU ? k!(b) : k!(b, length(ndrange) == 3 ? WG3 : WG2))(args...; ndrange))

"""
    residual!(R, X, P, ∇V, τ, η, γ, _Δ, top)

Momentum residual of the penalised (Schur complement) Stokes problem, R = R(V) for the unknowns X = views of the
velocity arrays (ghost and Dirichlet values in the parent arrays). The interface of DynamicRelaxationTools.
"""
function residual!(R, X, P, ∇V, τ, η, γ, _Δ, top)
    Vx, Vy, Vz = parent(X[1]), parent(X[2]), parent(X[3])
    launch(bc_x!, (size(Vy, 2), size(Vy, 3)), Vy); launch(bc_x!, (size(Vz, 2), size(Vz, 3)), Vz)
    launch(bc_y!, (size(Vx, 1), size(Vx, 3)), Vx); launch(bc_y!, (size(Vz, 1), size(Vz, 3)), Vz)
    launch(bc_z!, (size(Vx, 1), size(Vx, 2)), Vx); launch(bc_z!, (size(Vy, 1), size(Vy, 2)), Vy)
    launch(stress!, size(η.v), τ.xx, τ.yy, τ.zz, τ.xy, τ.xz, τ.yz, ∇V, Vx, Vy, Vz, η.c, η.xy, η.xz, η.yz, γ, _Δ)
    launch(momentum!, size(R[2]), R[1], R[2], R[3], τ.xx, τ.yy, τ.zz, τ.xy, τ.xz, τ.yz, P, _Δ, top)
    return nothing
end

"R = R(u) + R₀(δ): the residual at u + δ, with Ru = R(u) and R₀ the residual with zero pressure and boundary values."
residual_dc!(R, X, Ru, args...) = (residual!(R, X, args...); foreach((r, r0) -> (r .+= r0), R, Ru); nothing)

############################################## PROBLEM ##############################################

"""
    problem(nc, T, backend; ns=4, γ=nothing, γfact=15, ε̇bg=1, top=0.5)

Arrays, viscosity and residual arguments on an nc³ grid. Pure shear boundary (and initial) velocities; γ = γfact·mean(η)
unless given (coarse levels get the fine γ). `top` scales the stress-free top rows of Ry (0.5: symmetric operator,
half control volume; the solution is unchanged).
"""
function problem(nc, T, backend; ns=4, γ=nothing, γfact=15, ε̇bg=1.0, top=0.5, ηavg=0, γmode=:const)
    nx = ny = nz = nc
    Δ  = (T(1 / nx), T(1 / ny), T(1 / nz)); _Δ = map(inv, Δ)
    z(d...) = KA.zeros(backend, T, d...)
    dev(A) = (B = KA.allocate(backend, T, size(A)); copyto!(B, T.(A)); B)
    # pure shear: Vx = x ε̇, Vy = -y ε̇, Vz = 0 (boundary values and initial guess, as InitialFields!)
    xv, yv = LinRange(-0.5, 0.5, nx + 1), LinRange(-0.5, 0.5, ny + 1)
    Vx = dev([ xv[i] * ε̇bg for i in 1:nx+1, j in 1:ny+2, k in 1:nz+2])
    Vy = dev([-yv[j] * ε̇bg for i in 1:nx+2, j in 1:ny+1, k in 1:nz+2])
    Vz = z(nx + 2, ny + 2, nz + 1)
    X  = (view(Vx, 2:nx, 2:ny+1, 2:nz+1), view(Vy, 2:nx+1, 1:ny+1, 2:nz+1), view(Vz, 2:nx+1, 2:ny+1, 2:nz))
    R  = map(c -> z(size(c)...), X)
    my = dev([Float64(j > 1) for i in 1:nx, j in 1:ny+1, k in 1:nz])      # Vy: bottom row (Dirichlet) fixed
    mask = (nothing, my, nothing)
    # viscosity
    η  = (; v=z(nx + 1, ny + 1, nz + 1), c=z(nx + 2, ny + 2, nz + 2), xy=z(nx + 1, ny + 1, nz), xz=z(nx + 1, ny, nz + 1),
            yz=z(nx, ny + 1, nz + 1))
    S  = dev(permutedims(hcat(collect(XC), collect(YC), collect(ZC), collect(RC), collect(Float64.(PH)))))
    # in z-slabs of ≤ 2e8 sample-inclusion tests (one long kernel can hit the GPU watchdog: Metal CommandBufferError)
    nk = max(1, floor(Int, 2e8 / ((nx + 1) * (ny + 1) * ns^3 * size(S, 2))))
    for k0 in 0:nk:nz
        launch(vertex_viscosity!, (nx + 1, ny + 1, min(nk, nz + 1 - k0)), η.v, S, map(T, η0), Δ, ns, ηavg, k0)
        KA.synchronize(backend)
    end
    launch(centre_edge_viscosity!, size(η.v), η.c, η.xy, η.xz, η.yz, η.v)
    γ  = γmode === :eta ? T(γfact) .* η.c :                          # γ/η = γfact in every cell
         γ === nothing ? T(γfact * sum(view(η.c, 2:nx+1, 2:ny+1, 2:nz+1)) / nc^3) : T(γ)
    τ  = (; xx=z(nx + 2, ny + 2, nz + 2), yy=z(nx + 2, ny + 2, nz + 2), zz=z(nx + 2, ny + 2, nz + 2),
            xy=z(nx + 1, ny + 1, nz + 2), xz=z(nx + 1, ny + 2, nz + 1), yz=z(nx + 2, ny + 1, nz + 1))
    P, ∇V = z(nx + 2, ny + 2, nz + 2), z(nx + 2, ny + 2, nz + 2)
    args = (P, ∇V, τ, η, γ, _Δ, T(top))
    return (; X, R, args, mask, V=(Vx, Vy, Vz), P, ∇V, η, γ, nc)
end

# Rediscretised levels nc, nc/2, ... (≥ nmin cells), each with its own arrays; the fine γ on every level
function levels(nc, T, backend; γ, ns=4, nmin=4, ηavg=0, γmode=:const, γfact=15)
    lv = []; m = nc; q = ns
    while true
        p = problem(m, T, backend; ns=min(q, 16), γ=(γmode === :eta ? nothing : γ), γfact, γmode, ηavg=(m == nc ? 0 : ηavg))
        push!(lv, (; R=p.R, x=p.X, args=p.args, mask=p.mask))
        (m ÷ 2 < nmin || isodd(m)) && break
        m ÷= 2; q *= 2
    end
    return lv
end

const LAYOUT = ((:face, :cell, :cell), (:cell, :node, :cell), (:cell, :cell, :face))   # Vx, Vy, Vz: linear transfer
# flux-preserving (Raviart–Thomas) transfer: linear along each velocity's normal, constant across
const LAYOUT_FLUX = ((:face, :cell_constant, :cell_constant), (:cell_constant, :node, :cell_constant),
                     (:cell_constant, :cell_constant, :face))

############################################## SOLVER ##############################################

sync(x) = KA.synchronize(get_backend(x))

function Stokes3D(; nc=32, backend=CPU(), T=Float64, precond=:jacobi, ϵ=(T == Float32 ? 1e-3 : 1e-6), rel_drop=1e-2, ϵ_floor=ϵ / 10,
                    c_fact=0.5, 𝐶=0.99, nout=(precond in (:bpx, :vcycle) ? 10 : 100), γfact=15, ns=4, itmax=500_000, nPH=200,
                    ardr=(precond !== :jacobi), dc=(T == Float32), smoother=:jacobi, transfer=:linear, ηavg=0, γmode=:const, verbose=true)
    precond in (:jacobi, :bpx, :vcycle, :edgestar, :vertexstar) ||
        throw(ArgumentError("precond: :jacobi, :bpx, :vcycle, :edgestar or :vertexstar"))
    pb = problem(nc, T, backend; ns, γfact, γmode)
    (; X, R, args, mask, P, ∇V, γ) = pb
    γp = γ isa Number ? γ : view(γ, 2:nc+1, 2:nc+1, 2:nc+1)          # PH update
    verbose && @printf("%s %s, nc = %d, γ = %.3e, η ∈ [%.1e, %.1e]\n", string(typeof(backend).name.name), T, nc, sum(γp) / length(γp),
                       minimum(pb.η.v), maximum(pb.η.v))
    # preconditioner and λmax
    sync(P); tsetup = @elapsed begin
        if precond === :jacobi
            pc = diagonal_preconditioner(residual!, R, X, args...; mask, base=:zero)
            Pc = map(copy, pc.P); s = pc.s
            λ  = λmax_lanczos(residual!, R, X, args...; D=pc.D, mask, k=20, base=:zero, bound=:ritz).λmax
            dr = DRParams(T; ardr, c_fact, 𝐶, nout, s)
        elseif precond in (:edgestar, :vertexstar)
            pl = patch_preconditioner(residual!, R, X, args...; mask, base=:zero,
                                      center=(precond === :edgestar ? :edge : :vertex))
            Pc = pl.M; s = pl.s
            λ  = λmax_lanczos(residual!, R, X, args...; M=Pc, mask, k=40, base=:zero, bound=:sharp).λmax
            dr = DRParams(T; ardr=true, 𝐶, nout, s)
        else
            Pc = MultilevelPreconditioner(residual!, levels(nc, T, backend; γ, ns, ηavg, γmode, γfact); kind=precond, smoother,
                                          layout=(transfer === :flux ? LAYOUT_FLUX : LAYOUT))
            λ  = λmax_multilevel!(Pc).λmax; s = Pc.s[]
            dr = DRParams(T; ardr=true, 𝐶, nout, s)
        end
        set_λmax!(dr, λ)
        sync(P)
    end
    # errors: momentum ‖(Rx, Ry, Rz)‖ and ‖∇V‖, relative to their values at the first check (one reference for the three
    # velocity components, as the original: a per-component reference makes the small Rz of the pure shear dominate)
    nrm(A) = sqrt(Float64(sum(abs2, A)))
    nrmV() = sqrt(sum(c -> nrm(c)^2, R))
    refV = refP = 1.0; errV = 1.0
    R0, ∂V = zeros_like(R), zeros_like(X)
    args0 = (args[1:4]..., zero(T), args[6:7]...)                       # γ = 0: Stokes residual (reference)
    nlev = precond in (:bpx, :vcycle) ? length(Pc.probs) : 1
    # defect correction: correction velocities (zero boundary values), zero pressure, own stresses and ∇V; same η, γ
    zl(A) = KA.zeros(backend, T, size(A)...)
    Vδ = dc ? map(zl, pb.V) : pb.V
    Xδ = (view(Vδ[1], 2:nc, 2:nc+1, 2:nc+1), view(Vδ[2], 2:nc+1, 1:nc+1, 2:nc+1), view(Vδ[3], 2:nc+1, 2:nc+1, 2:nc))
    argsδ = dc ? (zl(P), zl(∇V), map(zl, args[3]), args[4:7]...) : args
    Ru, Rδ = dc ? (zeros_like(R), zeros_like(R)) : (R, R)
    iter = 0; err = 1.0; ePt = 1.0; itPH = 0
    sync(P); tsolve = @elapsed if !dc
        # direct: DR on u, pressure updated after each inner solve
        for outer in 1:nPH
            itPH = outer
            (err < ϵ) && break
            (!isfinite(err) || err > 1e3) && (@warn "diverged at itPH = $outer"; break)
            itPT = 0; ϵ_dr = 0.0; done = false
            while !done && err > ϵ && iter < itmax
                iter += 1; itPT += 1
                residual!(R, X, args...)
                update_dr_parameters!(dr, R, R0, ∂V, Pc, iter; mask)
                dr_update!(X, ∂V, R, Pc, dr; mask)
                if itPT == 1 || iter % nout == 0
                    if outer == 1 && itPT == 1
                        residual!(R, X, args0...); refV, refP = nrmV(), nrm(∇V); residual!(R, X, args...)
                    end
                    errV = nrmV() / refV; ePt = nrm(∇V) / refP; err = max(errV, ePt)
                    # inner tolerance (as ϵrel of the original): drop of the momentum residual within this PH iteration,
                    # down to ϵ_floor (default ϵ/10, both precisions; Float32: keep it above the rounding floor of the
                    # momentum residual, ≈ 1e-6..1e-5 for nc = 32..128, i.e. ϵ ≳ 1e-3)
                    itPT == 1 && (ϵ_dr = max(rel_drop * errV, ϵ_floor))
                    done = itPT > 1 && errV <= ϵ_dr
                end
            end
            verbose && @printf("  itPH = %03d iter = %06d iter/nc = %5.0f  err = %.3e  [V = %.3e, ∇V = %.3e]\n",
                               outer, iter, iter / nc, err, errV, ePt)
            verbose && flush(stdout)
            view(P, 2:nc+1, 2:nc+1, 2:nc+1) .-= γp .* view(∇V, 2:nc+1, 2:nc+1, 2:nc+1)       # PH pressure update
            invalidate!(dr)
            sync(P)
        end
    else
        # defect correction: per PH iteration, R(u) once, then DR on the correction δ from δ = 0 with the residual
        # R(u) + R₀(δ) (R affine: R₀ = the residual with zero pressure and zero boundary values), and u += δ at the end.
        # The DR updates act on the small δ, so they keep their digits in Float32 (u += α d loses those below eps·|u|).
        # references as the direct iteration: after its first DR iteration (the pure shear guess has ∇V = 0)
        iter = 1; residual!(R, X, args...)
        update_dr_parameters!(dr, R, R0, ∂V, Pc, iter; mask); dr_update!(X, ∂V, R, Pc, dr; mask)
        residual!(R, X, args0...); refV, refP = nrmV(), nrm(∇V)
        for outer in 1:nPH
            itPH = outer
            residual!(R, X, args...)                                               # R(u), ∇V(u)
            errV = nrmV() / refV; ePt = nrm(∇V) / refP; err = max(errV, ePt)
            verbose && @printf("  itPH = %03d iter = %06d iter/nc = %5.0f  err = %.3e  [V = %.3e, ∇V = %.3e]\n",
                               outer, iter, iter / nc, err, errV, ePt)
            verbose && flush(stdout)
            (err < ϵ) && break
            (!isfinite(err) || err > 1e3) && (@warn "diverged at itPH = $outer"; break)
            foreach(copyto!, Ru, R)
            foreach(A -> fill!(A, zero(T)), Vδ); foreach(A -> fill!(A, zero(T)), ∂V); invalidate!(dr)
            ϵ_dr = max(rel_drop * errV, ϵ_floor); itPT = 0
            while iter < itmax
                iter += 1; itPT += 1
                residual_dc!(Rδ, Xδ, Ru, argsδ...)
                update_dr_parameters!(dr, Rδ, R0, ∂V, Pc, iter; mask)
                dr_update!(Xδ, ∂V, Rδ, Pc, dr; mask)
                if iter % nout == 0
                    eδ = sqrt(sum(c -> nrm(c)^2, Rδ)) / refV
                    (eδ <= ϵ_dr || !isfinite(eδ) || eδ > 1e10) && break
                end
            end
            iter >= itmax && break
            foreach((x, d) -> (x .+= d), X, Xδ)                                    # u += δ
            residual!(R, X, args...)                                               # ∇V(u) for the PH update
            view(P, 2:nc+1, 2:nc+1, 2:nc+1) .-= γp .* view(∇V, 2:nc+1, 2:nc+1, 2:nc+1)
            sync(P)
        end
    end
    @printf("RESULT,%s,%s,%d,%s,%d,%d,%d,%.2e,%.3f,%.3f,%.3f\n", string(typeof(backend).name.name), T, nc,
            string(precond) * (precond in (:bpx, :vcycle) ? "/$smoother/$transfer/η$ηavg" : "") * (γmode === :eta ? "/γη" : "") *
            (dc ? "+dc" : ""),
            nlev, itPH, iter, err, tsetup, tsolve, 1e3 * tsolve / max(iter, 1)); flush(stdout)
    return (; iter, itPH, err, tsetup, tsolve, pb)
end

############################################## MAIN ##############################################

if abspath(PROGRAM_FILE) == @__FILE__
    dev = isempty(ARGS) ? "cpu" : ARGS[1]
    nc  = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 32
    pcs = length(ARGS) > 2 ? Symbol.(ARGS[3:end]) : [:jacobi, :bpx, :vcycle]
    if dev == "metal"
        using Metal; backend, T = Metal.MetalBackend(), Float32
    elseif dev == "cuda"
        using CUDA; backend, T = CUDA.CUDABackend(), Float64
    else
        backend, T = CPU(), dev == "cpu32" ? Float32 : Float64
    end
    println("RESULT,backend,T,nc,precond,levels,itPH,iter,err,tsetup,tsolve,ms_per_iter")
    ϵ = haskey(ENV, "EPS") ? parse(Float64, ENV["EPS"]) : (T == Float32 ? 1e-3 : 1e-6)
    dc = haskey(ENV, "DC") ? ENV["DC"] == "1" : T == Float32                             # DC=0 / DC=1
    smoother = Symbol(get(ENV, "SMOOTHER", "jacobi"))      # multilevel: jacobi, star, chebyshev, chebyshev_star
    transfer = Symbol(get(ENV, "TRANSFER", "linear"))      # multilevel: linear, flux
    γfact    = parse(Float64, get(ENV, "GFACT", "15"))     # γ = γfact × mean(η_c)
    ηavg     = parse(Int, get(ENV, "ETAAVG", "0"))         # coarse levels: 0 harmonic, 1 arithmetic, 2 geometric
    γmode    = Symbol(get(ENV, "GMODE", "const"))          # const: γ = γfact mean(η); eta: γ = γfact η (per cell)
    Base.invokelatest(Stokes3D; nc=16, backend, T, precond=pcs[1], ϵ, dc, smoother, transfer, verbose=false)   # compile
    for p in pcs
        Base.invokelatest(Stokes3D; nc, backend, T, precond=p, ϵ, dc, smoother, transfer, γfact, ηavg, γmode)
    end
end
