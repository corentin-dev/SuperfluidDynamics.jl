# Multi-rank MPI tests: run with `mpiexec -n 2 julia --project=. test/mpi_tests.jl`
# (not from runtests.jl, single-process).
using MPI
MPI.Init()

using Test
using SuperfluidDynamics
using SuperfluidDynamics: energy
using Printf

comm = MPI.COMM_WORLD
rank, nrank = MPI.Comm_rank(comm), MPI.Comm_size(comm)

@testset "MPI diagnostics ($nrank ranks)" begin
    # --- 2D NS: uniform velocity, analytic kinetic energy ----------------
    # u = v = 1 on a Lx x Ly box:  E = ½ ∫ (u² + v²) dA = Lx·Ly.
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    field = Field(grid, ComplexField(); ndims=2)
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), 0.01, 1, 1)
    fill!(parent(field.ux), 1.0)
    fill!(parent(field.uy), 1.0)
    E = energy(n)[2]
    @test abs(E - grid.Lx * grid.Ly) / (grid.Lx * grid.Ly) < 1e-12

    
    Eall = MPI.Allreduce(E, +, comm) / nrank
    @test Eall == E

    
    fieldc = Field(grid, ComplexField())
    X = reshape(vec(fieldc.x), :, 1); Y = reshape(vec(fieldc.y), 1, :)
    @. fieldc.ϕ = exp(-0.5 * (X^2 + Y^2))
    SuperfluidDynamics.normalize!(fieldc)
    param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=10.0, Ω=0.0,
                                      pot=PotentialQuadratic(fieldc, γx=1.0, γy=1.0))
    ngp = NumModelCrankNicolson(fieldc, param, 0.01, 2, 2)
    Egp = energy(ngp)
    for e in Egp
    
        @test MPI.Allreduce(e, +, comm) / nrank ≈ e rtol = 1e-12
    end

    
    nrm = SuperfluidDynamics.norm(fieldc)
    @test abs(nrm - 1.0) < 1e-12
end

# k=(1,1) Taylor-Green decay.
@testset "MPI NS Taylor-Green decay ($nrank ranks)" begin
    grid = Grid((32, 32), ((-π, π), (-π, π)))
    field = Field(grid, ComplexField(); ndims=2)
    ν, Δt, nsteps = 0.01, 0.01, 40
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), Δt, nsteps, 1)
    taylor_green!(field)
    E0 = energy(n)[2]
    for _ in 1:nsteps
        SuperfluidDynamics.timeStep!(n)
    end
    @test energy(n)[2] / E0 ≈ exp(-4 * ν * nsteps * Δt) rtol = 1e-6
end

# Same anisotropic oscillator as in runtests.jl: ω = {ωx, ωy, 2ωx}.
@testset "MPI BdG analytic spectrum ($nrank ranks)" begin
    grid = Grid((20, 20), ((-6.0, 6.0), (-6.0, 6.0)))
    field = Field(grid, ComplexField())
    ωx, ωy = 1.0, sqrt(2.0)
    @. field.ϕ = exp(-ωx * field.x^2 / 2 - ωy * field.y^2 / 2)
    field.ϕ ./= sqrt(sum(abs2, field.ϕ) * grid.Δx * grid.Δy)
    pot = PotentialQuadratic(field; γx=ωx, γy=ωy^2)
    param = BdGParameters(coeffΔ=-0.5, β=0.0, pot=pot, Ω=0.0)
    n = NumModelBdG(field, param, 1, 1; nev=3)
    SuperfluidDynamics.timeStep!(n)
    @test n.mu ≈ (ωx + ωy) / 2 atol = 1e-3
    @test length(n.ωs) == 3
    @test all(abs.(n.ωs .- [ωx, ωy, 2ωx]) .< 1e-3)

    @test MPI.Allreduce(n.ωs, +, comm) ./ nrank ≈ n.ωs
end

# ξmax_global on a DISTRIBUTED grid.
@testset "MPI ξmax_global is the global (4/9) bound ($nrank ranks)" begin
    for dims in ((48, 48), (48, 48, 48))
        g = Grid(dims, ntuple(_ -> (-2π, 2π), length(dims)))
        f = Field(g, ComplexField(); ndims=(length(dims) == 3 ? 3 : 1))
        p = SuperfluidDynamics.Plan(f)
        ξmax = SuperfluidDynamics.ξmax_global(p)
        expected = (4 / 9) * minimum((π / g.Δ[d])^2 for d in 1:length(dims))
        @test ξmax ≈ expected rtol = 1e-12
    
        @test MPI.Allreduce(ξmax, +, comm) / nrank ≈ ξmax rtol = 0 atol = 0
    end
end

# NS energy across rank counts.
@testset "MPI NS energy is rank-count invariant ($nrank ranks)" begin
    grid = Grid((48, 48, 48), ntuple(_ -> (-π, π), 3))
    field = Field(grid, ComplexField(); ndims=3)
    ν, Δt, nsteps = 0.01, 0.01, 10
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), Δt, nsteps, 10 * nsteps)
    # analytic function of the coordinates: no RNG layout dependence
    @. field.ux = sin(field.x) * cos(field.y) * cos(field.z)
    @. field.uy = -cos(field.x) * sin(field.y) * cos(field.z)
    @. field.uz = sin(field.x) * sin(field.y) * sin(field.z)

    fill!(parent(field.uz), 0.0)
    E0 = energy(n)[2]
    for _ in 1:nsteps
        SuperfluidDynamics.timeStep!(n)
    end
    E1 = energy(n)[2]
    ratio = E1 / E0
    # 1-rank IFRK4 reference value.
    REF = 0.9940159046469497
    @test ratio ≈ REF rtol = 1e-12
    rank == 0 && println("   [rank-invariance] ratio E1/E0 = ", ratio)
end

@testset "MPI ARGLE 3D external velocity on non-cubic grid ($nrank ranks)" begin
    grid = Grid((20, 16, 24), ((0.0, 2π), (0.0, 2π), (0.0, 2π)))
    field = Field(grid, ComplexField())
    @. field.ϕ = exp(-((field.x - π)^2 + (field.y - π)^2 + (field.z - π)^2) / 0.5)
    normalize!(field)
    pot = PotentialExternalVelocity(field; α=2.0)
    param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=1.0, pot=pot)
    n = NumModelExternalVelocity(field, param, 0.01, 3, 100)
    for _ in 1:3
        SuperfluidDynamics.timeStep!(n)
    end
    @test all(isfinite, parent(field.ϕ))
    nrm = norm(field)
    @test nrm > 0
    @test MPI.Allreduce(nrm, +, comm) / nrank ≈ nrm rtol = 1e-12
end

@testset "MPI GP Crank-Nicolson Newton+Krylov ($nrank ranks)" begin
    grid = Grid((32, 32), ((-6.0, 6.0), (-6.0, 6.0)))
    field = Field(grid, ComplexField())
    @. field.ϕ = exp(-0.5 * (field.x^2 + field.y^2))
    normalize!(field)
    pot = PotentialQuadratic(field; γx=1.0, γy=1.0)
    param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=50.0, Ω=0.2, pot=pot)
    n = NumModelCrankNicolson(field, param, 0.02, 5, 100; nnewton=15, tolnewton=1e-8)
    E0 = energy(n)[4]
    for _ in 1:5
        SuperfluidDynamics.timeStep!(n)
    end
    E1 = energy(n)[4]
    @test E1 < E0
    @test MPI.Allreduce(E1, +, comm) / nrank ≈ E1 rtol = 1e-12
    @test norm(field) ≈ 1.0 atol = 1e-10
end

@testset "MPI GP Split2 with rotation ($nrank ranks)" begin
    grid = Grid((32, 32), ((-6.0, 6.0), (-6.0, 6.0)))
    field = Field(grid, ComplexField())
    @. field.ϕ = exp(-0.5 * ((field.x - 0.5)^2 + (field.y + 0.3)^2))
    normalize!(field)
    pot = PotentialQuadratic(field; γx=1.0, γy=1.0)
    param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=10.0, Ω=0.5, pot=pot)
    n = NumModelSplit2(field, param, 0.01, 10, 100)
    for _ in 1:10
        SuperfluidDynamics.timeStep!(n)
    end
    E = energy(n)[4]
    @test isfinite(E)
    @test MPI.Allreduce(E, +, comm) / nrank ≈ E rtol = 1e-12
    @test norm(field) ≈ 1.0 atol = 1e-10
end

if rank == 0
    println("MPI tests done on $nrank ranks")
end
MPI.Finalize()
