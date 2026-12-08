using Test
using SuperfluidDynamics
using PencilArrays: localgrid

relerr(a, b) = abs(maximum(abs.(a .- b))) / abs(maximum(abs.(b)))

# Tolerances for the derivative comparisons.
const TOL_FFT = 1e-10
const TOL_FD  = 1e-3

function set_mode_2d!(field, m, n_)
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    Lx, Ly = field.g.Lx, field.g.Ly
    kx, ky = 2π*m/Lx, 2π*n_/Ly
    field.ϕ .= exp.(1im * (kx * X .+ ky * Y))
    return kx, ky
end

function set_mode_3d!(field, m, n_, p)
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    Z = reshape(vec(field.z), 1, 1, :)
    Lx, Ly, Lz = field.g.Lx, field.g.Ly, field.g.Lz
    kx, ky, kz = 2π*m/Lx, 2π*n_/Ly, 2π*p/Lz
    field.ϕ .= exp.(1im * (kx * X .+ ky * Y .+ kz * Z))
    return kx, ky, kz
end

@testset "2D FFT derivatives (rotation=true)" begin
    field = Field(Grid((64, 64), ((-12, 12), (-12, 12))), ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=true)
    plan = Plan(field)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FFT
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FFT
    @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FFT
    @test relerr(gf.ry, -X .* gf.dy)   < TOL_FFT
end

@testset "3D FFT derivatives (rotation=true)" begin
    field = Field(Grid((48, 48, 48), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    Z = reshape(vec(field.z), 1, 1, :)
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=true)
    plan = Plan(field)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FFT
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FFT
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FFT
    @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FFT
    @test relerr(gf.ry, -X .* gf.dy)   < TOL_FFT
end

@testset "2D FFT derivatives (rotation=false)" begin
    field = Field(Grid((64, 64), ((-12, 12), (-12, 12))), ComplexField())
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=false)
    plan = Plan(field)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FFT
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FFT
end

@testset "3D FFT derivatives (rotation=false)" begin
    field = Field(Grid((48, 48, 48), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=false)
    plan = Plan(field)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FFT
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FFT
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FFT
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FFT
end

@testset "2D FD derivatives (rotation=true)" begin
    field = Field(Grid((128, 128), ((-12, 12), (-12, 12))), ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=true)
    plan = Plan(field; t=SuperfluidDynamics.FiniteDifferencePlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FD
    @test relerr(gf.ry, -X .* gf.dy)   < TOL_FD
end

@testset "2D FD derivatives (rotation=false)" begin
    field = Field(Grid((128, 128), ((-12, 12), (-12, 12))), ComplexField())
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.FiniteDifferencePlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
end

@testset "3D FD derivatives (rotation=true)" begin
    field = Field(Grid((64, 64, 64), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=true)
    plan = Plan(field; t=SuperfluidDynamics.FiniteDifferencePlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FD
end

@testset "3D FD derivatives (rotation=false)" begin
    field = Field(Grid((64, 64, 64), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.FiniteDifferencePlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FD
end

# Compact periodic: 6th order, so TOL_FD applies.
@testset "2D compact derivatives (rotation=true)" begin
    field = Field(Grid((128, 128), ((-12, 12), (-12, 12))), ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=true)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FD
    @test relerr(gf.ry, -X .* gf.dy)   < TOL_FD
end

@testset "2D compact derivatives (rotation=false)" begin
    field = Field(Grid((128, 128), ((-12, 12), (-12, 12))), ComplexField())
    kx, ky = set_mode_2d!(field, 2, 3)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
end

@testset "3D compact derivatives (rotation=true)" begin
    field = Field(Grid((64, 64, 64), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=true)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FD
    @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FD
    @test relerr(gf.ry, -X .* gf.dy)   < TOL_FD
end

@testset "3D compact derivatives (rotation=false)" begin
    field = Field(Grid((64, 64, 64), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
    kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
    @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FD
    @test relerr(gf.dz,  1im * kz * ϕ) < TOL_FD
    @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FD
    @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FD
end

# Compact Dirichlet: boundary layer on the first/last two points.
@testset "2D compact Dirichlet (non-periodic) derivatives" begin
    n, L = 64, 4.0
    c = π / L
    field = Field(Grid((n, n), ((-L/2, L/2), (-L/2, L/2))), ComplexField())
    sx = sin.(c * (reshape(field.x, :, 1) .+ L/2))
    sy = sin.(c * (reshape(field.y, 1, :) .+ L/2))
    cx_ = cos.(c * (reshape(field.x, :, 1) .+ L/2))
    cy_ = cos.(c * (reshape(field.y, 1, :) .+ L/2))
    field.ϕ .= sx * sy
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(1, 1)))
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    I = 3:(n - 2)
    @test relerr(parent(gf.dx)[I, I],  (c * cx_ * sy)[I, I])    < TOL_FD
    @test relerr(parent(gf.dy)[I, I],  (c * sx * cy_)[I, I])    < TOL_FD
    @test relerr(parent(gf.ddx)[I, I], (-c^2 * sx * sy)[I, I])  < TOL_FD
    @test relerr(parent(gf.ddy)[I, I], (-c^2 * sx * sy)[I, I])  < TOL_FD
end

@testset "2D compact mixed axes (x periodic, y Dirichlet)" begin
    n, L = 64, 4.0
    c, kp = π / L, 2π / L
    field = Field(Grid((n, n), ((-L/2, L/2), (-L/2, L/2))), ComplexField())
    sx = exp.(1im * kp * reshape(field.x, :, 1))     # periodic in x
    sy = sin.(c * (reshape(field.y, 1, :) .+ L/2))   # Dirichlet in y
    cy_ = cos.(c * (reshape(field.y, 1, :) .+ L/2))
    field.ϕ .= sx * sy
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(0, 1)))
    @assert isa(plan.ax, SuperfluidDynamics.CompactAxis)      # x -> periodic
    @assert isa(plan.ay, SuperfluidDynamics.CompactAxisNP)    # y -> Dirichlet
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    I = 3:(n - 2)
    @test relerr(gf.dx, 1im * kp * sx * sy) < TOL_FD
    @test relerr(parent(gf.dy)[:, I],  (c * sx * cy_)[:, I])    < TOL_FD
    @test relerr(parent(gf.ddy)[:, I], (-c^2 * sx * sy)[:, I])  < TOL_FD
end

@testset "3D compact Dirichlet (non-periodic) derivatives" begin
    n, L = 40, 4.0
    c = π / L
    field = Field(Grid((n, n, n), ((-L/2, L/2), (-L/2, L/2), (-L/2, L/2))), ComplexField())
    X = reshape(field.x, :, 1, 1); Y = reshape(field.y, 1, :, 1); Z = reshape(field.z, 1, 1, :)
    sx = sin.(c * (X .+ L/2)); cx_ = cos.(c * (X .+ L/2))
    sy = sin.(c * (Y .+ L/2)); cy_ = cos.(c * (Y .+ L/2))
    sz = sin.(c * (Z .+ L/2)); cz_ = cos.(c * (Z .+ L/2))
    field.ϕ .= sx .* sy .* sz
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(1, 1, 1)))
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    I = 3:(n - 2)
    @test relerr(parent(gf.dx)[I, I, I],  (c * cx_ .* sy .* sz)[I, I, I])    < TOL_FD
    @test relerr(parent(gf.dy)[I, I, I],  (c * sx .* cy_ .* sz)[I, I, I])    < TOL_FD
    @test relerr(parent(gf.dz)[I, I, I],  (c * sx .* sy .* cz_)[I, I, I])    < TOL_FD
    @test relerr(parent(gf.ddx)[I, I, I], (-c^2 * sx .* sy .* sz)[I, I, I])  < TOL_FD
    @test relerr(parent(gf.ddy)[I, I, I], (-c^2 * sx .* sy .* sz)[I, I, I])  < TOL_FD
    @test relerr(parent(gf.ddz)[I, I, I], (-c^2 * sx .* sy .* sz)[I, I, I])  < TOL_FD
end

# Compact Neumann, even mirror: the grid is periodic-style (last point L-dx, not L), so
# the mirror is about the GRID POINTS — field cos(c x), c = 2π/x_n.
@testset "2D compact Neumann (non-periodic) derivatives" begin
    n, L = 64, 4.0
    field = Field(Grid((n, n), ((0.0, L), (0.0, L))), ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    c = 2π / vec(field.x)[end]      # even about x = 0 and x = x_n
    field.ϕ .= cos.(c * X) * cos.(c * Y)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(2, 2)))
    @test isa(plan.ax, SuperfluidDynamics.CompactAxisNeu)
    @test isa(plan.ay, SuperfluidDynamics.CompactAxisNeu)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    @test relerr(parent(gf.dx),  (-c * sin.(c * X)) * cos.(c * Y))  < TOL_FD
    @test relerr(parent(gf.dy),  cos.(c * X) * (-c * sin.(c * Y)))  < TOL_FD
    @test relerr(parent(gf.ddx), (-c^2 * cos.(c * X)) * cos.(c * Y)) < TOL_FD
    @test relerr(parent(gf.ddy), cos.(c * X) * (-c^2 * cos.(c * Y))) < TOL_FD
    # the Neumann condition itself: the 1st derivative vanishes on the walls
    @test maximum(abs.(parent(gf.dx)[1, :]))  < 1e-12
    @test maximum(abs.(parent(gf.dx)[end, :])) < 1e-12
    errs = Float64[]
    for m in (64, 128)
        gm = Field(Grid((m, m), ((0.0, L), (0.0, L))), ComplexField())
        Xm = reshape(vec(gm.x), :, 1); Ym = reshape(vec(gm.y), 1, :)
        cm = 2π / vec(gm.x)[end]
        gm.ϕ .= cos.(cm * Xm) * cos.(cm * Ym)
        gfm = GradientField(gm; rotation=false)
        pm = Plan(gm; t=SuperfluidDynamics.CompactPlan(bcs=(2, 2)))
        SuperfluidDynamics.computeDerivatives!(gfm, pm, gm.ϕ)
        ex = (-cm * sin.(cm * Xm)) * cos.(cm * Ym)
        push!(errs, maximum(abs.(parent(gfm.dx)[3:m-2, 3:m-2] .- ex[3:m-2, 3:m-2])))
    end
    @test 5.5 < log2(errs[1] / errs[2]) < 6.5
end

@testset "2D compact mixed axes (x Neumann, y periodic)" begin
    n, L = 64, 4.0
    field = Field(Grid((n, n), ((0.0, L), (-L/2, L/2))), ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    c = 2π / vec(field.x)[end]         # Neumann in x (even about the grid ends)
    kp = 2π / L                        # periodic in y
    field.ϕ .= cos.(c * X) * exp.(1im * kp * Y)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(2, 0)))
    @test isa(plan.ax, SuperfluidDynamics.CompactAxisNeu)   # x -> Neumann
    @test isa(plan.ay, SuperfluidDynamics.CompactAxis)      # y -> periodic
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    @test relerr(parent(gf.dx),  (-c * sin.(c * X)) * exp.(1im * kp * Y))  < TOL_FD
    @test relerr(parent(gf.ddx), (-c^2 * cos.(c * X)) * exp.(1im * kp * Y)) < TOL_FD
    @test relerr(parent(gf.dy),  cos.(c * X) .* (1im * kp * exp.(1im * kp * Y)))  < TOL_FD
    @test relerr(parent(gf.ddy), cos.(c * X) .* (-(kp^2) * exp.(1im * kp * Y))) < TOL_FD
end

@testset "3D compact Neumann (non-periodic) derivatives" begin
    n, L = 40, 4.0
    field = Field(Grid((n, n, n), ((0.0, L), (0.0, L), (0.0, L))), ComplexField())
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    Z = reshape(vec(field.z), 1, 1, :)
    c = 2π / vec(field.x)[end]
    field.ϕ .= cos.(c * X) .* cos.(c * Y) .* cos.(c * Z)
    gf = GradientField(field; rotation=false)
    plan = Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(2, 2, 2)))
    @test isa(plan.ax, SuperfluidDynamics.CompactAxisNeu)
    @test isa(plan.ay, SuperfluidDynamics.CompactAxisNeu)
    @test isa(plan.az, SuperfluidDynamics.CompactAxisNeu)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    @test relerr(parent(gf.dx),  (-c * sin.(c * X)) .* cos.(c * Y) .* cos.(c * Z))  < TOL_FD
    @test relerr(parent(gf.dy),  cos.(c * X) .* (-c * sin.(c * Y)) .* cos.(c * Z))  < TOL_FD
    @test relerr(parent(gf.dz),  cos.(c * X) .* cos.(c * Y) .* (-c * sin.(c * Z)))  < TOL_FD
    @test relerr(parent(gf.ddx), (-c^2 * cos.(c * X)) .* cos.(c * Y) .* cos.(c * Z)) < TOL_FD
    @test relerr(parent(gf.ddy), cos.(c * X) .* (-c^2 * cos.(c * Y)) .* cos.(c * Z)) < TOL_FD
    @test relerr(parent(gf.ddz), cos.(c * X) .* cos.(c * Y) .* (-c^2 * cos.(c * Z))) < TOL_FD
end

# Odd grid sizes.
@testset "derivatives on odd grid sizes (FFT, FD, compact: periodic/Dirichlet/Neumann)" begin
    for n in (29, 31, 33)
        field = Field(Grid((n, n), ((-12, 12), (-12, 12))), ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        kx, ky = set_mode_2d!(field, 2, 3)
        gf = GradientField(field; rotation=true)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field), field.ϕ)
        ϕ = field.ϕ
        @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
        @test relerr(gf.dy,  1im * ky * ϕ) < TOL_FFT
        @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
        @test relerr(gf.ddy, -ky^2 * ϕ)   < TOL_FFT
        @test relerr(gf.rx,  Y .* gf.dx)   < TOL_FFT
        @test relerr(gf.ry, -X .* gf.dy)   < TOL_FFT

        field = Field(Grid((n, n), ((-12, 12), (-12, 12))), ComplexField())
        kx, ky = set_mode_2d!(field, 2, 3)
        gf = GradientField(field; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field; t=SuperfluidDynamics.FiniteDifferencePlan()), field.ϕ)
        ϕ = field.ϕ
        @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
        @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD

        field = Field(Grid((n, n), ((-12, 12), (-12, 12))), ComplexField())
        kx, ky = set_mode_2d!(field, 2, 3)
        gf = GradientField(field; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field; t=SuperfluidDynamics.CompactPlan()), field.ϕ)
        ϕ = field.ϕ
        @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
        @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FD

        Ld = 4.0; c = π / Ld
        field = Field(Grid((n, n), ((-Ld/2, Ld/2), (-Ld/2, Ld/2))), ComplexField())
        sx = sin.(c * (reshape(field.x, :, 1) .+ Ld/2)); cx_ = cos.(c * (reshape(field.x, :, 1) .+ Ld/2))
        sy = sin.(c * (reshape(field.y, 1, :) .+ Ld/2)); cy_ = cos.(c * (reshape(field.y, 1, :) .+ Ld/2))
        field.ϕ .= sx * sy
        gf = GradientField(field; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(1, 1))), field.ϕ)
        I = 3:(n - 2)
        @test relerr(parent(gf.dx)[I, I],  (c * cx_ * sy)[I, I])   < TOL_FD
        @test relerr(parent(gf.ddx)[I, I], (-c^2 * sx * sy)[I, I]) < TOL_FD

        Ln = 4.0
        field = Field(Grid((n, n), ((0.0, Ln), (0.0, Ln))), ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        cn = 2π / vec(field.x)[end]        # even about both walls (as above)
        field.ϕ .= cos.(cn * X) * cos.(cn * Y)
        gf = GradientField(field; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field; t=SuperfluidDynamics.CompactPlan(bcs=(2, 2))), field.ϕ)
        @test relerr(parent(gf.dx), (-cn * sin.(cn * X)) * cos.(cn * Y)) < TOL_FD
        @test relerr(parent(gf.ddx), (-cn^2 * cos.(cn * X)) * cos.(cn * Y)) < TOL_FD
        @test maximum(abs.(parent(gf.dx)[1, :])) < 1e-12
        @test maximum(abs.(parent(gf.dx)[end, :])) < 1e-12
    end

    for n in (29, 31)
        field = Field(Grid((n, n, n), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
        kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
        gf = GradientField(field; rotation=true)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field), field.ϕ)
        ϕ = field.ϕ
        @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FFT
        @test relerr(gf.ddx, -kx^2 * ϕ)   < TOL_FFT
        @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FFT

        field = Field(Grid((n, n, n), ((-12, 12), (-12, 12), (-12, 12))), ComplexField())
        kx, ky, kz = set_mode_3d!(field, 2, 3, 4)
        gf = GradientField(field; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gf, Plan(field; t=SuperfluidDynamics.CompactPlan()), field.ϕ)
        ϕ = field.ϕ
        @test relerr(gf.dx,  1im * kx * ϕ) < TOL_FD
        @test relerr(gf.ddz, -kz^2 * ϕ)   < TOL_FD
    end
end

# GPU compact: CUDA Thomas, one thread per grid line (cyclic-corrected on periodic
# axes, plain on Dirichlet). Skipped without CUDA.
@testset "CompactPlan on GPU arrays" begin
    have_gpu = try
        using CUDA
        CUDA.ndevices() > 0
    catch
        false
    end
    if have_gpu
        using CUDA
        CUDA.device!(0)

        nx, ny = 32, 24

        fc = Field(Grid((nx, ny), ((-4, 4), (-4, 4))), ComplexField())
        fc.ϕ .= exp.(1im * (0.5 .* fc.x .+ 0.7 .* fc.y)) .* (1.0 .+ 0.3 .* sin.(0.3 .* fc.x) .* cos.(0.4 .* fc.y))
        gfc = GradientField(fc; rotation=false)
        pc = Plan(fc; t=SuperfluidDynamics.CompactPlan())
        @test isa(pc, SuperfluidDynamics.PlanCompact2D)
        SuperfluidDynamics.computeDerivatives!(gfc, pc, fc.ϕ)

        fg = Field(Grid((nx, ny), ((-4, 4), (-4, 4)); array_type=CuArray), ComplexField())
        pg = Plan(fg; t=SuperfluidDynamics.CompactPlan())
        @test isa(pg, SuperfluidDynamics.PlanCompactGPU2D)
        fg.ϕ .= exp.(1im * (0.5 .* fg.x .+ 0.7 .* fg.y)) .* (1.0 .+ 0.3 .* sin.(0.3 .* fg.x) .* cos.(0.4 .* fg.y))
        gfg = GradientField(fg; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gfg, pg, fg.ϕ)
        CUDA.synchronize()

        gpu_rel(a, b) =
            sqrt(real(sum(abs.(collect(parent(a)) - parent(b)).^2))) /
            sqrt(real(sum(abs.(parent(b)).^2)))
        @test gpu_rel(gfg.dx, gfc.dx)  < 1e-10
        @test gpu_rel(gfg.ddx, gfc.ddx) < 1e-10
        @test gpu_rel(gfg.dy, gfc.dy)  < 1e-10
        @test gpu_rel(gfg.ddy, gfc.ddy) < 1e-10

        fr = Field(Grid((nx, ny), ((-4, 4), (-4, 4)); array_type=CuArray), RealField())
        pr = Plan(fr; t=SuperfluidDynamics.CompactPlan())
        @test isa(pr, SuperfluidDynamics.PlanCompactGPU2D)
        fr.ϕ .= sin.(0.3 .* fr.x) .* cos.(0.4 .* fr.y)
        gfr = GradientField(fr; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gfr, pr, fr.ϕ)
        CUDA.synchronize()
        fr_c = Field(Grid((nx, ny), ((-4, 4), (-4, 4))), RealField())
        fr_c.ϕ .= sin.(0.3 .* fr_c.x) .* cos.(0.4 .* fr_c.y)
        pc_r = Plan(fr_c; t=SuperfluidDynamics.CompactPlan())
        gfc_r = GradientField(fr_c; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gfc_r, pc_r, fr_c.ϕ)
        @test gpu_rel(gfr.dx, gfc_r.dx) < 1e-10
        @test gpu_rel(gfr.ddy, gfc_r.ddy) < 1e-10

        N3 = 16
        fg3 = Field(Grid((N3, N3, N3), ((-4, 4), (-4, 4), (-4, 4)); array_type=CuArray),
                    ComplexField())
        pg3 = Plan(fg3; t=SuperfluidDynamics.CompactPlan())
        @test isa(pg3, SuperfluidDynamics.PlanCompactGPU3D)
        fg3.ϕ .= exp.(1im * (0.3 .* fg3.x .+ 0.5 .* fg3.y .+ 0.7 .* fg3.z))
        gfg3 = GradientField(fg3; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gfg3, pg3, fg3.ϕ)
        CUDA.synchronize()
        fc3 = Field(Grid((N3, N3, N3), ((-4, 4), (-4, 4), (-4, 4))), ComplexField())
        fc3.ϕ .= exp.(1im * (0.3 .* fc3.x .+ 0.5 .* fc3.y .+ 0.7 .* fc3.z))
        pc3 = Plan(fc3; t=SuperfluidDynamics.CompactPlan())
        gfc3 = GradientField(fc3; rotation=false)
        SuperfluidDynamics.computeDerivatives!(gfc3, pc3, fc3.ϕ)
        @test gpu_rel(gfg3.dx, gfc3.dx)  < 1e-10
        @test gpu_rel(gfg3.dy, gfc3.dy)  < 1e-10
        @test gpu_rel(gfg3.dz, gfc3.dz)  < 1e-10
        @test gpu_rel(gfg3.ddx, gfc3.ddx) < 1e-10
        @test gpu_rel(gfg3.ddy, gfc3.ddy) < 1e-10
        @test gpu_rel(gfg3.ddz, gfc3.ddz) < 1e-10

        cgx, cgy = π / 8, π / 8   # sin(π(x+4)/8) vanishes at x=±4
        fd = Field(Grid((nx, ny), ((-4, 4), (-4, 4)); array_type=CuArray), ComplexField())
        fd.ϕ .= sin.(cgx .* (fd.x .+ 4)) .* sin.(cgy .* (fd.y .+ 4))
        gfd = GradientField(fd; rotation=false)
        pdd = Plan(fd; t=SuperfluidDynamics.CompactPlan(bcs=(1, 1)))
        @test isa(pdd.ax, SuperfluidDynamics.CompactAxisGPU_np)
        @test isa(pdd.ay, SuperfluidDynamics.CompactAxisGPU_np)
        SuperfluidDynamics.computeDerivatives!(gfd, pdd, fd.ϕ)
        CUDA.synchronize()
        fcd = Field(Grid((nx, ny), ((-4, 4), (-4, 4))), ComplexField())
        fcd.ϕ .= sin.(cgx .* (fcd.x .+ 4)) .* sin.(cgy .* (fcd.y .+ 4))
        gcd = GradientField(fcd; rotation=false)
        pcd = Plan(fcd; t=SuperfluidDynamics.CompactPlan(bcs=(1, 1)))
        SuperfluidDynamics.computeDerivatives!(gcd, pcd, fcd.ϕ)
        @test gpu_rel(gfd.dx, gcd.dx)  < 1e-10
        @test gpu_rel(gfd.dy, gcd.dy)  < 1e-10
        @test gpu_rel(gfd.ddx, gcd.ddx) < 1e-10
        @test gpu_rel(gfd.ddy, gcd.ddy) < 1e-10

        # 3D Dirichlet and Neumann on GPU
        for bcs in ((1, 1, 1), (2, 2, 2))
            fg3d = Field(Grid((N3, N3, N3), ((-4, 4), (-4, 4), (-4, 4)); array_type=CuArray), ComplexField())
            fc3d = Field(Grid((N3, N3, N3), ((-4, 4), (-4, 4), (-4, 4))), ComplexField())
            if bcs == (1, 1, 1)
                c3 = π / 8
                fg3d.ϕ .= sin.(c3 .* (fg3d.x .+ 4)) .* sin.(c3 .* (fg3d.y .+ 4)) .* sin.(c3 .* (fg3d.z .+ 4))
                fc3d.ϕ .= sin.(c3 .* (fc3d.x .+ 4)) .* sin.(c3 .* (fc3d.y .+ 4)) .* sin.(c3 .* (fc3d.z .+ 4))
            else
                c3 = 2π / (vec(fc3d.x)[end] + 4)
                fg3d.ϕ .= cos.(c3 .* (fg3d.x .+ 4)) .* cos.(c3 .* (fg3d.y .+ 4)) .* cos.(c3 .* (fg3d.z .+ 4))
                fc3d.ϕ .= cos.(c3 .* (fc3d.x .+ 4)) .* cos.(c3 .* (fc3d.y .+ 4)) .* cos.(c3 .* (fc3d.z .+ 4))
            end
            gfg3d = GradientField(fg3d; rotation=false)
            gfc3d = GradientField(fc3d; rotation=false)
            SuperfluidDynamics.computeDerivatives!(gfg3d, Plan(fg3d; t=SuperfluidDynamics.CompactPlan(bcs=bcs)), fg3d.ϕ)
            SuperfluidDynamics.computeDerivatives!(gfc3d, Plan(fc3d; t=SuperfluidDynamics.CompactPlan(bcs=bcs)), fc3d.ϕ)
            CUDA.synchronize()
            @test gpu_rel(gfg3d.dx, gfc3d.dx)   < 1e-10
            @test gpu_rel(gfg3d.dy, gfc3d.dy)   < 1e-10
            @test gpu_rel(gfg3d.dz, gfc3d.dz)   < 1e-10
            @test gpu_rel(gfg3d.ddx, gfc3d.ddx) < 1e-10
            @test gpu_rel(gfg3d.ddy, gfc3d.ddy) < 1e-10
            @test gpu_rel(gfg3d.ddz, gfc3d.ddz) < 1e-10
        end

        pgs = Plan(fg; t=SuperfluidDynamics.CompactPlan(backend=:spectral))
        @test isa(pgs, SuperfluidDynamics.PlanCompactFFT2D)
        @test_throws ErrorException Plan(fr; t=SuperfluidDynamics.CompactPlan(backend=:spectral))
    end
end

# Linear case (β = V = Ω = 0): ψ̂(t) = exp(i·coeffΔ·k²·t) ψ̂(0).
@testset "GP explicit RK: plane-wave order and norm preservation (2D)" begin
    grid = Grid((32, 32), ((-2π, 2π), (-2π, 2π)))
    coeffΔ = -0.5
    T = 0.4
    k2 = 2.0
    nrm(a) = sqrt(sum(abs.(a) .^ 2))
    function run(stepper, nsteps)
        field = Field(grid, ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        @. field.ϕ = exp(1im * (X + Y))
        pot = PotentialZero(field)
        param = GrossPitaevskiiParameters(coeffΔ=coeffΔ, β=0.0, Ω=0.0, pot=pot)
        n = NumModelGPRK(field, param, T / nsteps, nsteps, 1; stepper=stepper)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        exf = Field(grid, ComplexField())
        Xe = reshape(vec(exf.x), :, 1); Ye = reshape(vec(exf.y), 1, :)
        @. exf.ϕ = exp(1im * (Xe + Ye))
        ψx = parent(exf.ϕ) .* exp(1im * coeffΔ * k2 * T)
        ψm = parent(field.ϕ)
        return nrm(ψm - ψx) / nrm(ψx), nrm(ψm) / nrm(ψx)
    end
    for (stepper, lo, hi) in (("RK1", 0.85, 1.15), ("RK2", 1.85, 2.15), ("RK4", 3.85, 4.15))
        e_c, n_c = run(stepper, 40)
        e_f, n_f = run(stepper, 80)
        order = log2(e_c / e_f)
        @test lo < order < hi
        @test abs(n_f - 1.0) < 5e-3
        @test e_f > 0.0
    end
end

# Nonlinear case (β > 0): mass conservation.
@testset "GP explicit RK: nonlinear mass conservation (2D)" begin
    grid = Grid((32, 32), ((-2π, 2π), (-2π, 2π)))
    function mass_rel(stepper, dt, T, β)
        field = Field(grid, ComplexField())
        @. field.ϕ = exp(-((field.x)^2 + (field.y)^2) / 6.0)
        m0 = sum(abs.(parent(field.ϕ)) .^ 2)
        pot = PotentialZero(field)
        param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=β, Ω=0.0, pot=pot)
        nsteps = round(Int, T / dt)
        n = NumModelGPRK(field, param, dt, nsteps, 1; stepper=stepper)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        m1 = sum(abs.(parent(field.ϕ)) .^ 2)
        return abs(m1 - m0) / m0
    end
    @test mass_rel("RK2", 0.004, 0.2, 2.0) < 1e-6
    @test mass_rel("RK4", 0.004, 0.2, 2.0) < 1e-7
end

# Temporal order per 2/3-filter placement (β > 0).
@testset "GP explicit RK: 2/3-filter placement and nonlinear temporal order (2D)" begin
    grid = Grid((32, 32), ((-2π, 2π), (-2π, 2π)))
    T = 0.1
    function state(filter, nsteps)
        field = Field(grid, ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        @. field.ϕ = (1 + 0.3 * cos(2X) + 0.2 * sin(3Y)) * exp(1im * X)
        parent(field.ϕ) ./= sqrt(sum(abs2, parent(field.ϕ)) / length(parent(field.ϕ)))
        param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=20.0, Ω=0.0, pot=PotentialZero(field))
        n = NumModelGPRK(field, param, T / nsteps, nsteps, 1; filter=filter)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        return copy(parent(field.ϕ))
    end
    dist(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))
    function order(filter)
        s = [state(filter, k) for k in (24, 48, 96)]
        return log2(dist(s[1], s[2]) / dist(s[2], s[3])), s[end]
    end
    op, sp = order(:product)
    os, ss = order(:solution)
    @test 3.8 < op < 4.2
    @test os < 2.0
    @test dist(sp, ss) > 1e-4
    fbad = Field(grid, ComplexField())
    @test_throws ArgumentError NumModelGPRK(fbad,
                                            GrossPitaevskiiParameters(coeffΔ=-0.5, β=20.0,
                                                                      pot=PotentialZero(fbad)),
                                            1e-3, 1, 1; filter=:kmax)
end

# Thomas-Fermi ground state, V = (x² + y²)/2.
@testset "GP imaginary time: Thomas-Fermi ground state (2D)" begin
    function ground_state(model; N=48, L=10.0, β=400.0, Δt=0.02, niter=1500)
        grid = Grid((N, N), ((-L, L), (-L, L)))
        field = Field(grid, ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        @. field.ϕ = exp(-0.5 * (X^2 + Y^2))
        normalize!(field)
        param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=β, Ω=0.0,
                                         pot=PotentialQuadratic(field, γx=1.0, γy=1.0))
        n = model(field, param, Δt, niter, 10 * niter)
        e0 = SuperfluidDynamics.energy(n)[4]
        for _ in 1:niter
            SuperfluidDynamics.timeStep!(n)
        end
        EΩ, EΔ, Eβ, e1 = SuperfluidDynamics.energy(n)
        mass = sum(abs2.(field.ϕ)) * grid.Δx * grid.Δy
        μtf = sqrt(β / π)
        return e0, e1, abs(e1 - 2μtf / 3) / (2μtf / 3), mass
    end
    for model in (NumModelBackwardEuler, NumModelBackwardEulerNoPrecond,
                  NumModelCrankNicolson, NumModelCrankNicolsonQuasiNewton)
        e0, e1, dE, mass = ground_state(model)
        @test e1 < e0
        @test dE < 0.03
        @test abs(mass - 1.0) < 1e-8
    end
end

# Splitting order on a periodic box with V = Ω = 0, by step refinement: 1 for Lie,
# 2 for Strang.
@testset "GP splitting: time order and mass conservation (2D)" begin
    function run_split(order, nsteps; N=32, L=2π, β=20.0, T=0.2)
        Δt = T / nsteps
        grid = Grid((N, N), ((-L, L), (-L, L)))
        field = Field(grid, ComplexField())
        X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
        @. field.ϕ = (1 + 0.3 * cos(X) + 0.2 * sin(2Y)) * exp(1im * 0.5X)
        normalize!(field)
        param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=β, Ω=0.0, pot=PotentialZero(field))
        n = order == 1 ? NumModelSplit1(field, param, Δt, nsteps, 10 * nsteps) :
                         NumModelSplit2(field, param, Δt, nsteps, 10 * nsteps)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        return copy(field.ϕ), sum(abs2.(field.ϕ))
    end
    for (order, lo, hi) in ((1, 0.85, 1.15), (2, 1.85, 2.15))
        nsteps = order == 1 ? (50, 100, 200) : (25, 50, 100)
        runs = [run_split(order, k) for k in nsteps]
        d = [sqrt(sum(abs2.(runs[i][1] .- runs[i + 1][1])) /
                  sum(abs2.(runs[i + 1][1]))) for i in 1:2]
        @test lo < log2(d[1] / d[2]) < hi
        masses = [r[2] for r in runs]
        @test maximum(abs.(masses .- masses[1])) < 1e-12
    end
end

@testset "3D vector FFT round-trip" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-3, 3)))
    field = Field(grid, ComplexField(); ndims=3)
    Lx, Ly, Lz = grid.Lx, grid.Ly, grid.Lz
    kx, ky, kz = 2π/Lx, 2π/Ly, 2π/Lz
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    Z = reshape(vec(field.z), 1, 1, :)
    field.ux .= sin.(kx*X) .* cos.(ky*Y)
    field.uy .= cos.(ky*Y) .* sin.(kz*Z)
    field.uz .= sin.(kz*Z)
    plan = Plan(field)
    # mul_all! outputs in the last-pencil layout (pen_z for 3D), ldiv_all! takes that
# back to pen_x.
    SuperfluidDynamics.mul_all!(plan.uz_hat, plan, field.u)
    back = SuperfluidDynamics.similar_data(field.u)
    SuperfluidDynamics.ldiv_all!(back, plan, plan.uz_hat)
    @test relerr(back[1], field.ux) < TOL_FFT
    @test relerr(back[2], field.uy) < TOL_FFT
    @test relerr(back[3], field.uz) < TOL_FFT
end

@testset "3D curl (FFT)" begin
    # Non-cubic box.
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-3, 3)))
    field = Field(grid, ComplexField(); ndims=3)
    Lx, Ly, Lz = grid.Lx, grid.Ly, grid.Lz
    kx, ky, kz = 2π/Lx, 2π/Ly, 2π/Lz
    X = reshape(vec(field.x), :, 1, 1); Y = reshape(vec(field.y), 1, :, 1)
    Z = reshape(vec(field.z), 1, 1, :)
    field.ux .= cos.(ky*Y)
    field.uy .= sin.(kz*Z)
    field.uz .= sin.(kx*X)
    ωx_ref = -kz * cos.(kz*Z)
    ωy_ref = -kx * cos.(kx*X)
    ωz_ref =  ky * sin.(ky*Y)
    gf = GradientField(field; rotation=false, laplacian=false, vorticity=true)
    plan = Plan(field)
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.u)
    ω = gf.ω
    @test length(gf.ωdata) == 3
    @test relerr(ω[1], ωx_ref) < TOL_FFT
    @test relerr(ω[2], ωy_ref) < TOL_FFT
    @test relerr(ω[3], ωz_ref) < TOL_FFT
end

@testset "norm and normalize!" begin
    field = Field(Grid((64, 64), ((-12, 12), (-12, 12))), ComplexField())
    Lx, Ly = field.g.Lx, field.g.Ly
    field.ϕ .= 1.0
    @test norm(field) ≈ sqrt(Lx * Ly)
    normalize!(field)
    @test norm(field) ≈ 1.0
end

function div_max(n, u_hat)
    gridξ = SuperfluidDynamics.spectral_grid(n.plan)
    d = similar(u_hat[1])
    @. d = gridξ[1] * u_hat[1]
    for i in 2:ndims(gridξ)
        @. d += gridξ[i] * u_hat[i]
    end
    return maximum(abs.(imag.(parent(d))))
end

@testset "NS projector" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-6, 6)))
    field = Field(grid, ComplexField(); ndims=3)
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), 0.01, 1, 1)
    for c in 1:3
        parent(field.u[c]) .= ComplexF64.(randn(size(parent(field.u[c])))) +
            1im * ComplexF64.(randn(size(parent(field.u[c]))))
    end
    SuperfluidDynamics.mul_all!(n.u_hat, n.plan, field.u)
    d0 = div_max(n, n.u_hat)
    @test d0 > 10
    SuperfluidDynamics.project!(n, n.u_hat)
    @test div_max(n, n.u_hat) < 1e-10 * d0
    # idempotency: projecting again changes nothing (to roundoff)
    u_before = copy(n.u_hat[1])
    SuperfluidDynamics.project!(n, n.u_hat)
    @test maximum(abs.(parent(n.u_hat[1]) .- parent(u_before))) <
          1e-12 * maximum(abs.(parent(u_before)))
end

@testset "NS taylor_green initialisation" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-6, 6)))
    field = Field(grid, ComplexField(); ndims=3)
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), 0.01, 1, 1)
    taylor_green!(field, grid.x, grid.y, grid.z)
    SuperfluidDynamics.mul_all!(n.u_hat, n.plan, field.u)
    @test div_max(n, n.u_hat) < 1e-10
end

# taylor_green! (3D) energy, closed form E = A² Lx Ly Lz / 16 · (1 + (kx/ky)²)
@testset "NS taylor_green energy (3D)" begin
    for (nx, ny, nz, rng) in ((32, 24, 40, ((-4, 4), (-5, 5), (-6, 6))),
                              (64, 48, 56, ((-3, 3), (-4, 4), (-5, 5))))
        grid = Grid((nx, ny, nz), rng)
        A = 1.3
        field = Field(grid, ComplexField(); ndims=3)
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.0), 0.01, 1, 1)
        taylor_green!(field, grid.x, grid.y, grid.z)
        for c in 1:3
            parent(field.u[c]) .*= A
        end
        E_num = SuperfluidDynamics.energy(n)[2]
        E_ana = 0.5 * A^2 * grid.Lx * grid.Ly * grid.Lz / 8 * (1 + (grid.Ly / grid.Lx)^2)
        @test abs(E_num - E_ana) / E_ana < 1e-12
    end
end

# Beltrami mode (u×ω = 0).
@testset "NS Beltrami decay" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-6, 6)))
    Lx, Ly, Lz = grid.Lx, grid.Ly, grid.Lz
    kx, ky, kz = 2π / Lx, 2π / Ly, 2π / Lz
    knorm = sqrt(kx^2 + ky^2 + kz^2)
    k̂ = [kx, ky, kz] / knorm
    b = [k̂[1], 0.3, k̂[3]]
    b .-= (sum(b .* k̂)) * k̂
    b ./= sqrt(sum(b .* b))
    k̂×b = [k̂[2] * b[3] - k̂[3] * b[2],
           k̂[3] * b[1] - k̂[1] * b[3],
           k̂[1] * b[2] - k̂[2] * b[1]]
    û = (b .- 1im * k̂×b) / 2

    for (ν, expect_exact_decay) in ((0.02, true), (0.0, false))
        field = Field(grid, ComplexField(); ndims=3)
        Δt, Nsteps = 0.01, 10
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), Δt, Nsteps, 1)
        X = reshape(grid.x, :, 1, 1)
        Y = reshape(grid.y, 1, :, 1)
        Z = reshape(grid.z, 1, 1, :)
        ph = exp.(1im * (kx * X .+ ky * Y .+ kz * Z))
        field.ux .= û[1] * ph
        field.uy .= û[2] * ph
        field.uz .= û[3] * ph
        u0 = [copy(parent(field.ux)), copy(parent(field.uy)), copy(parent(field.uz))]
        for _ in 1:Nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        decay = exp(-ν * knorm^2 * Nsteps * Δt)
        for c in 1:3
            err = maximum(abs.(parent(field.u[c]) .- decay * u0[c])) / maximum(abs.(u0[c]))
            @test err < 1e-8
        end
    end
end

# RK4 order: at ν=0 the semi-implicit step is plain RK4 on the nonlinear term.
@testset "NS RK4 convergence order" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-6, 6)))
    A = 2.0
    t_final = 0.1
    ν = 0.0

    function run(dt)
        field = Field(grid, ComplexField(); ndims=3)
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), dt,
                           Int(t_final / dt), 1)
        taylor_green!(field, grid.x, grid.y, grid.z)
        for c in 1:3
            parent(field.u[c]) .*= A
        end
        for _ in 1:Int(t_final / dt)
            SuperfluidDynamics.timeStep!(n)
        end
        return [parent(field.ux), parent(field.uy), parent(field.uz)]
    end

    ref = run(t_final / 1000)
    e1 = run(t_final / 4)
    e2 = run(t_final / 8)
    e3 = run(t_final / 16)
    function nrm_err(e)
        sqrt(sum(abs.(e[1] .- ref[1]).^2) + sum(abs.(e[2] .- ref[2]).^2) +
             sum(abs.(e[3] .- ref[3]).^2))
    end
    o1 = log(nrm_err(e1) / nrm_err(e2)) / log(2)
    o2 = log(nrm_err(e2) / nrm_err(e3)) / log(2)
    @test 3.8 < o1 < 4.2
    @test 3.8 < o2 < 4.2
end

# Taylor-Green evolution.
@testset "NS Taylor-Green time integration" begin
    grid = Grid((32, 24, 40), ((-4, 4), (-5, 5), (-6, 6)))
    field = Field(grid, ComplexField(); ndims=3)
    Δt, Nsteps = 0.02, 40
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), Δt, Nsteps, 1)
    taylor_green!(field, grid.x, grid.y, grid.z)
    E0 = SuperfluidDynamics.energy(n)[2]
    Emax = E0
    for _ in 1:Nsteps
        SuperfluidDynamics.timeStep!(n)
        E = SuperfluidDynamics.energy(n)[2]
        Emax = max(Emax, E)
        @test div_max(n, n.u_hat) < 1e-8 * maximum(abs.(parent(n.u_hat[1])))
    end
    E = SuperfluidDynamics.energy(n)[2]
    @test E < E0
    @test E > 0.5 * E0
    @test Emax < 1.01 * E0
end

# Navier-Stokes 2D
# 2D vector field: FFT round-trip (NS velocity field, ndims=2)
@testset "2D vector FFT round-trip" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    field = Field(grid, ComplexField(); ndims=2)
    Lx, Ly = grid.Lx, grid.Ly
    kx, ky = 2π / Lx, 2π / Ly
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    field.ux .= sin.(kx * X) .* cos.(ky * Y)
    field.uy .= cos.(ky * Y) .* sin.(kx * X)
    plan = Plan(field)
    # mul_all! outputs in the last direction's layout (pen_y for 2D); ldiv_all!
    # takes that back to pen_x.
    SuperfluidDynamics.mul_all!(plan.uy_hat, plan, field.u)
    back = SuperfluidDynamics.similar_data(field.u)
    SuperfluidDynamics.ldiv_all!(back, plan, plan.uy_hat)
    @test relerr(back[1], field.ux) < TOL_FFT
    @test relerr(back[2], field.uy) < TOL_FFT
end

@testset "NS projector 2D" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    field = Field(grid, ComplexField(); ndims=2)
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), 0.01, 1, 1)
    for c in 1:2
        parent(field.u[c]) .= ComplexF64.(randn(size(parent(field.u[c])))) +
            1im * ComplexF64.(randn(size(parent(field.u[c]))))
    end
    SuperfluidDynamics.mul_all!(n.u_hat, n.plan, field.u)
    d0 = div_max(n, n.u_hat)
    @test d0 > 1
    SuperfluidDynamics.project!(n, n.u_hat)
    @test div_max(n, n.u_hat) < 1e-10 * d0
    # idempotency: projecting again changes nothing (to roundoff)
    u_before = copy(n.u_hat[1])
    SuperfluidDynamics.project!(n, n.u_hat)
    @test maximum(abs.(parent(n.u_hat[1]) .- parent(u_before))) <
          1e-12 * maximum(abs.(parent(u_before)))
end

# taylor_green! (2D).
@testset "NS taylor_green initialisation 2D" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    field = Field(grid, ComplexField(); ndims=2)
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), 0.01, 1, 1)
    taylor_green!(field, grid.x, grid.y)
    SuperfluidDynamics.mul_all!(n.u_hat, n.plan, field.u)
    @test div_max(n, n.u_hat) < 1e-10
end

# taylor_green! (2D) energy, closed form E = A² Lx Ly / 8 · (1 + (kx/ky)²)
@testset "NS taylor_green energy (2D)" begin
    for (nx, ny, rng) in ((32, 24, ((-4, 4), (-5, 5))),
                          (64, 48, ((-3, 3), (-4, 4))))
        grid = Grid((nx, ny), rng)
        A = 1.3
        field = Field(grid, ComplexField(); ndims=2)
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.0), 0.01, 1, 1)
        taylor_green!(field, grid.x, grid.y)
        for c in 1:2
            parent(field.u[c]) .*= A
        end
        E_num = SuperfluidDynamics.energy(n)[2]
        E_ana = 0.5 * A^2 * grid.Lx * grid.Ly / 4 * (1 + (grid.Ly / grid.Lx)^2)
        @test abs(E_num - E_ana) / E_ana < 1e-12
    end
end

# 2D shear flow.
@testset "NS 2D shear-flow decay" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    Ly = grid.Ly
    ky = 2π / Ly
    U0 = 2.0
    for ν in (0.3, 0.0)
        field = Field(grid, ComplexField(); ndims=2)
        Δt, Nsteps = 0.01, 20
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), Δt, Nsteps, 1)
        Y = reshape(vec(grid.y), 1, :)
        field.ux .= U0 * sin.(ky * Y)
        field.uy .= 0
        u0 = copy(parent(field.ux))
        for _ in 1:Nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        decay = exp(-ν * ky^2 * Nsteps * Δt)
        err = maximum(abs.(parent(field.ux) .- decay * u0)) / maximum(abs.(u0))
        @test err < 1e-8
        @test maximum(abs.(parent(field.uy))) < 1e-8
    end
end

# RK4 order (2D).
@testset "NS RK4 convergence order 2D" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    Lx, Ly = grid.Lx, grid.Ly
    kx1, ky = 2π / Lx, 2π / Ly
    kx2 = 4π / Lx
    X = reshape(vec(grid.x), :, 1); Y = reshape(vec(grid.y), 1, :)
    # two superposed divergence-free modes.
    ux0 = sin.(kx1 * X) .* cos.(ky * Y) + sin.(kx2 * X) .* cos.(ky * Y)
    uy0 = -(kx1 / ky) .* cos.(kx1 * X) .* sin.(ky * Y) -
          (kx2 / ky) .* cos.(kx2 * X) .* sin.(ky * Y)
    A = 1.0
    t_final = 0.1
    ν = 0.0

    function run(dt)
        field = Field(grid, ComplexField(); ndims=2)
        n = NumModelRK4Imp(field, NavierStokesParameters(; ν=ν), dt,
                           Int(t_final / dt), 1)
        field.ux .= A * ux0
        field.uy .= A * uy0
        for _ in 1:Int(t_final / dt)
            SuperfluidDynamics.timeStep!(n)
        end
        return [parent(field.ux), parent(field.uy)]
    end

    ref = run(t_final / 1000)
    e1 = run(t_final / 4)
    e2 = run(t_final / 8)
    e3 = run(t_final / 16)
    function nrm_err(e)
        sqrt(sum(abs.(e[1] .- ref[1]).^2) + sum(abs.(e[2] .- ref[2]).^2))
    end
    @test maximum(abs.(ref[1] .- A * ux0)) > 1e-3
    o1 = log(nrm_err(e1) / nrm_err(e2)) / log(2)
    o2 = log(nrm_err(e2) / nrm_err(e3)) / log(2)
    @test 3.8 < o1 < 4.2
    @test 3.8 < o2 < 4.2
end

# Taylor-Green evolution (2D).
@testset "NS Taylor-Green time integration 2D" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    field = Field(grid, ComplexField(); ndims=2)
    Δt, Nsteps = 0.02, 40
    n = NumModelRK4Imp(field, NavierStokesParameters(; ν=0.01), Δt, Nsteps, 1)
    taylor_green!(field, grid.x, grid.y)
    E0 = SuperfluidDynamics.energy(n)[2]
    Emax = E0
    for _ in 1:Nsteps
        SuperfluidDynamics.timeStep!(n)
        E = SuperfluidDynamics.energy(n)[2]
        Emax = max(Emax, E)
        @test div_max(n, n.u_hat) < 1e-8 * maximum(abs.(parent(n.u_hat[1])))
    end
    E = SuperfluidDynamics.energy(n)[2]
    @test E < E0
    @test E > 0.5 * E0
    @test Emax < 1.01 * E0
end


# Regularised vortex ψ = A(r) e^{iθ}, A(r) = r/√(r²+a²):
# u_s = 2|alpha| r/(r²+a²) e_theta.
@testset "NSGP regularised vortex superfluid velocity (2D)" begin
    grid = Grid((64, 64), ((-8, 8), (-8, 8)))
    fgp = Field(grid, ComplexField(); ndims=2)
    fns = Field(grid, ComplexField(); ndims=2)
    a, α = 0.8, -0.02
    X = vec(grid.x); Y = vec(grid.y)
    X2 = reshape(X, :, 1); Y2 = reshape(Y, 1, :)
    r2 = X2.^2 .+ Y2.^2
    r  = sqrt.(r2)
    # regularised quantum vortex: psi = A(r) e^{i theta}, A = r/sqrt(r^2+a^2)
    fgp.ϕ .= (r ./ sqrt.(r2 .+ a^2)) .* exp.(1im * atan.(Y2, X2))
    p = NSGPParameters(; α=α, ν=0.0, β=1.0, ρn=0.5, ρs=0.5,
                       Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.05, one_way=true)
    n = NumModelNSGP(fgp, fns, p, 0.01, 1, 1; stepper="RK2Imp")
    SuperfluidDynamics.compute_u_adv_Fns!(n, n.phihat, n.u_hat)
    usx = real.(collect(n.us_phys[1])); usy = real.(collect(n.us_phys[2]))
    r_s = sqrt.(r2 .+ 1e-8)
    mag = sqrt.(usx .^ 2 .+ usy .^ 2)
    etx, ety = -Y2 ./ r_s, X2 ./ r_s          # e_theta
    # 1) the regularised core is finite and bounded (no 1/r singularity)
    @test all(isfinite.(usx)) && all(isfinite.(usy))
    @test maximum(mag[r .< 1.2a]) < 2 * abs(α) / a
    # 2) away from the core u_s ~ |u| e_theta (annulus, away from corners).
    outer = (r .> 4a) .& (r .< 7a)
    cosang = sum(mag[outer] .* (usx[outer] .* etx[outer] .+ usy[outer] .* ety[outer])) /
             sum(mag[outer] .^ 2)
    @test cosang > 0.95
    # 3) the velocity is non-trivial there (it is a vortex, not a frozen field)
    @test maximum(mag[outer]) > 0.05 * (2 * abs(α) / a)
end

# Real GP field, one-way coupling.
@testset "NSGP real GP field: u_s = 0 and stable one-way NS evolution (2D)" begin
    grid = Grid((48, 36), ((-4, 4), (-5, 5)))
    fgp = Field(grid, ComplexField(); ndims=2)
    fns = Field(grid, ComplexField(); ndims=2)
    @. fgp.ϕ = 1.0 + 0.5 * exp(-(fgp.x^2 + fgp.y^2))
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    @. fns.ux = sin(ky * fns.y) * cos(kx * fns.x)
    @. fns.uy = -cos(ky * fns.y) * sin(kx * fns.x)
    p = NSGPParameters(; α=-0.01, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                       Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.1, one_way=true)
    n = NumModelNSGP(fgp, fns, p, 0.005, 10, 1; stepper="RK2Imp")
    SuperfluidDynamics.compute_u_adv_Fns!(n, n.phihat, n.u_hat)
    @test maximum(abs.(real.(parent(n.us_phys[1])))) < 1e-10
    @test maximum(abs.(real.(parent(n.us_phys[2])))) < 1e-10
    N0 = sum(abs2.(parent(fgp.ϕ)))
    for _ in 1:10
        SuperfluidDynamics.timeStep!(n)
        @test all(isfinite.(parent(n.phihat)))
        @test all(isfinite.(parent(n.u_hat[1])))
    end
    g = SuperfluidDynamics.spectral_grid(n.plan)
    d = @. g.x * n.u_hat[1] + g.y * n.u_hat[2]
    @test maximum(abs.(parent(d))) < 1e-9 * maximum(abs.(parent(n.u_hat[1])))
    N = sum(abs2.(parent(fgp.ϕ)))
    @test abs(N - N0) < 1e-5 * N0
end

@testset "NSGP two-way 2D coupled evolution stays finite and divergence-free" begin
    grid = Grid((48, 36), ((-4, 4), (-5, 5)))
    fgp = Field(grid, ComplexField(); ndims=2)
    fns = Field(grid, ComplexField(); ndims=2)
    a = 1.0
    X = reshape(vec(fgp.x), :, 1); Y = reshape(vec(fgp.y), 1, :)
    r2 = X.^2 .+ Y.^2
    r = sqrt.(r2)
    A = r ./ sqrt.(r2 .+ a^2)
    fgp.ϕ .= A .* exp.(1im * atan.(Y, X))
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    @. fns.ux = 0.3 * sin(ky * fns.y) * cos(kx * fns.x)
    @. fns.uy = -0.3 * cos(ky * fns.y) * sin(kx * fns.x)
    p = NSGPParameters(; α=-0.01, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                       Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.1)
    n = NumModelNSGP(fgp, fns, p, 0.003, 8, 1; stepper="RK2Imp")
    SuperfluidDynamics.compute_u_adv_Fns!(n, n.phihat, n.u_hat)
    @test maximum(abs.(real.(parent(n.fns_phys[1])))) > 1e-6
    @test maximum(abs.(real.(parent(n.fns_phys[2])))) > 1e-6
    for _ in 1:8
        SuperfluidDynamics.timeStep!(n)
        @test all(isfinite.(parent(n.phihat)))
        @test all(isfinite.(parent(n.u_hat[1])))
    end
    g = SuperfluidDynamics.spectral_grid(n.plan)
    d = @. g.x * n.u_hat[1] + g.y * n.u_hat[2]
    @test maximum(abs.(parent(d))) < 1e-9 * maximum(abs.(parent(n.u_hat[1])))
end

# NSGP in 3D
@testset "NSGP 3D: z-invariant state vs 2D" begin
    N, L = 24, 4.0
    g2 = Grid((N, N), ((-L, L), (-L, L)))
    g3 = Grid((N, N, N), ((-L, L), (-L, L), (-L, L)))
    function setup(g, nd)
        fgp = Field(g, ComplexField(); ndims=nd)
        fns = Field(g, ComplexField(); ndims=nd)
        X = reshape(vec(fgp.x), :, 1, (nd == 3 ? (1,) : ())...)
        Y = reshape(vec(fgp.y), 1, :, (nd == 3 ? (1,) : ())...)
        r2 = X .^ 2 .+ Y .^ 2
        fgp.ϕ .= (sqrt.(r2) ./ sqrt.(r2 .+ 1.0)) .* exp.(1im .* atan.(Y, X))
        k = 2π / (2L)
        @. fns.ux = 0.3 * sin(k * fns.y) * cos(k * fns.x)
        @. fns.uy = -0.3 * cos(k * fns.y) * sin(k * fns.x)
        nd == 3 && (fns.uz .= 0)
        p = NSGPParameters(; α=-0.01, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                           Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.1)
        return NumModelNSGP(fgp, fns, p, 0.003, 4, 1; stepper="RK2Imp"), fgp, fns
    end
    n2, fgp2, fns2 = setup(g2, 2)
    n3, fgp3, fns3 = setup(g3, 3)

    # every z-slice of the 3D array (raw, memory == logical order for a Field)
    # against the 2D array
    close2d(a3, a2; tol=1e-9) = all(1:N) do k
        maximum(abs.(a3[:, :, k] .- a2)) <= tol * max(maximum(abs.(a2)), 1e-30)
    end

    SuperfluidDynamics.compute_u_adv_Fns!(n2, n2.phihat, n2.u_hat)
    SuperfluidDynamics.compute_u_adv_Fns!(n3, n3.phihat, n3.u_hat)
    @test maximum(abs.(real.(parent(n2.fns_phys[1])))) > 1e-6
    for c in 1:2
        @test close2d(real.(parent(n3.fns_phys[c])), real.(parent(n2.fns_phys[c])))
    end
    @test maximum(abs.(parent(n3.fns_phys[3]))) <
          1e-9 * maximum(abs.(parent(n3.fns_phys[1])))

    for _ in 1:4
        SuperfluidDynamics.timeStep!(n2)
        SuperfluidDynamics.timeStep!(n3)
    end
    @test close2d(parent(fns3.u[1]), parent(fns2.u[1]))
    @test close2d(parent(fns3.u[2]), parent(fns2.u[2]))
    @test close2d(parent(fgp3.ϕ), parent(fgp2.ϕ))
    @test maximum(abs.(parent(fns3.u[3]))) <
          1e-9 * maximum(abs.(parent(fns3.u[1])))
end

@testset "NSGP 3D: tilted vortex line, finite, divergence-free, friction dissipative" begin
    N, L = 16, 4.0
    g = Grid((N, N, N), ((-L, L), (-L, L), (-L, L)))
    fgp = Field(g, ComplexField(); ndims=3)
    fns = Field(g, ComplexField(); ndims=3)
    X = reshape(vec(fgp.x), :, 1, 1)
    Y = reshape(vec(fgp.y), 1, :, 1)
    Z = reshape(vec(fgp.z), 1, 1, :)
    φ = π / 6                                   # line direction (0, sin φ, cos φ)
    U = X
    V = @. Y * cos(φ) - Z * sin(φ)
    r2 = @. U^2 + V^2
    fgp.ϕ .= (sqrt.(r2) ./ sqrt.(r2 .+ 1.0)) .* exp.(1im .* atan.(V, U))
    k = 2π / (2L)
    @. fns.ux = 0.3 * sin(k * fns.y) * cos(k * fns.x) * cos(k * fns.z)
    @. fns.uy = -0.3 * cos(k * fns.y) * sin(k * fns.x) * cos(k * fns.z)
    fns.uz .= 0
    p = NSGPParameters(; α=-0.01, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                       Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.1)
    n = NumModelNSGP(fgp, fns, p, 0.003, 4, 1; stepper="RK2Imp")

    SuperfluidDynamics.compute_u_adv_Fns!(n, n.phihat, n.u_hat)
    work = sum(c -> sum(real.(parent(n.fns_phys[c])) .* real.(parent(n.w_phys[c]))), 1:3)
    @test maximum(abs.(real.(parent(n.fns_phys[1])))) > 1e-6
    @test work < 0

    for _ in 1:4
        SuperfluidDynamics.timeStep!(n)
        @test all(isfinite.(parent(n.phihat)))
        @test all(isfinite.(parent(n.u_hat[1])))
    end
    gξ = SuperfluidDynamics.spectral_grid(n.plan)
    d = @. gξ.x * n.u_hat[1] + gξ.y * n.u_hat[2] + gξ.z * n.u_hat[3]
    @test maximum(abs.(parent(d))) < 1e-9 * maximum(abs.(parent(n.u_hat[1])))
end


# Linear mutual friction F = -1/2 rb |w_s| (u_n - u_s) is an internal force: total
@testset "HVBK total momentum conservation, div-free, energy decay (2D)" begin
    grid = Grid((48, 36), ((-4, 4), (-5, 5)))
    fn = Field(grid, ComplexField(); ndims=2)
    fs = Field(grid, ComplexField(); ndims=2)
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    @. fn.ux = sin(ky * fn.y) * cos(kx * fn.x)
    @. fn.uy = -cos(ky * fn.y) * sin(kx * fn.x)
    @. fs.ux = 0.7 * cos(ky * fs.y) * sin(kx * fs.x)
    @. fs.uy = 0.7 * sin(ky * fs.y) * cos(kx * fs.x)
    p = HVBKParameters(; ν=0.01, νs=0.001, rb=1.5, ρn=1.0, ρs=1.0)
    n = NumModelHVBK(fn, fs, p, 0.01, 40, 1; stepper="RK2")
    mom() = [p.ρn * real(sum(parent(fn.u[c]))) + p.ρs * real(sum(parent(fs.u[c]))) for c in 1:2]
    P0 = mom()
    # natural momentum scale
    Pscale = (grid.n[1] * grid.Δx * grid.Δy) * (maximum(abs.(parent(fn.ux))) + maximum(abs.(parent(fs.ux))))
    E0 = SuperfluidDynamics.energy(n)[4]
    Pmax = 0.0
    for _ in 1:40
        SuperfluidDynamics.timeStep!(n)
        Pmax = max(Pmax, maximum(abs.(mom() .- P0)))
        g = SuperfluidDynamics.spectral_grid(n.plan)
        @test maximum(abs.(parent(@. g.x * n.un_hat[1] + g.y * n.un_hat[2]))) <
              1e-9 * maximum(abs.(parent(n.un_hat[1])))
    end
    E1 = SuperfluidDynamics.energy(n)[4]
    @test Pmax < 1e-13 * Pscale
    @test E1 < E0
    @test E1 > 0.3 * E0
end

# rb = 0, superfluid at rest.
@testset "HVBK zero-friction: rest superfluid stays at rest (2D)" begin
    grid = Grid((48, 36), ((-4, 4), (-5, 5)))
    fn = Field(grid, ComplexField(); ndims=2)
    fs = Field(grid, ComplexField(); ndims=2)
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    @. fn.ux = sin(ky * fn.y) * cos(kx * fn.x)
    @. fn.uy = -cos(ky * fn.y) * sin(kx * fn.x)
    @. fs.ux = 0.0
    @. fs.uy = 0.0
    p = HVBKParameters(; ν=0.01, νs=0.01, rb=0.0, ρn=1.0, ρs=1.0)
    n = NumModelHVBK(fn, fs, p, 0.01, 20, 1; stepper="RK2")
    for _ in 1:20
        SuperfluidDynamics.timeStep!(n)
    end
    @test maximum(abs.(parent(fs.ux))) < 1e-12
    @test maximum(abs.(parent(fs.uy))) < 1e-12
    @test maximum(abs.(parent(fn.ux))) > 0.1
end

# 3D: both steppers.
@testset "HVBK 3D evolution finite, momentum-conserving" begin
    grid = Grid((20, 16, 20), ((-3, 3), (-4, 4), (-3, 3)))
    fn = Field(grid, ComplexField(); ndims=3)
    fs = Field(grid, ComplexField(); ndims=3)
    kx, ky, kz = 2π / grid.Lx, 2π / grid.Ly, 2π / grid.Lz
    @. fn.ux = sin(ky * fn.y) * cos(kx * fn.x)
    @. fn.uy = -cos(ky * fn.y) * sin(kx * fn.x)
    @. fn.uz = 0.0
    @. fs.ux = 0.7 * cos(ky * fs.y) * sin(kx * fs.x)
    @. fs.uy = 0.7 * sin(ky * fs.y) * cos(kx * fs.x)
    @. fs.uz = 0.3 * sin(kz * fs.z)
    p = HVBKParameters(; ν=0.01, νs=0.001, rb=1.5, ρn=1.0, ρs=1.0)
    for stepper in ("RK1", "RK2")
        n = NumModelHVBK(fn, fs, p, 0.008, 6, 1; stepper=stepper)
        mom() = [p.ρn * real(sum(parent(fn.u[c]))) + p.ρs * real(sum(parent(fs.u[c]))) for c in 1:3]
        P0 = mom()
        Pscale = (grid.n[1] * grid.Δx * grid.Δy * grid.Δz) * (maximum(abs.(parent(fn.ux))) + maximum(abs.(parent(fs.ux))))
        Pmax = 0.0
        for _ in 1:6
            SuperfluidDynamics.timeStep!(n)
            Pmax = max(Pmax, maximum(abs.(mom() .- P0)))
            @test all(isfinite.(parent(n.un_hat[1])))
            @test all(isfinite.(parent(n.us_hat[1])))
        end
        @test Pmax < 1e-12 * Pscale
    end
end

@testset "ARGLE 3D external velocity: isotropy under axis relabeling" begin
    # psi1 carries an advection term −i u·∇ and a potential term |u|^2/(−4·coeffD).
    N, U0, cD = 32, 0.3, -0.5
    grid = Grid((N, N, N), ((0.0, 2π), (0.0, 2π), (0.0, 2π)))
    f0(x, y, z) = 0.0
    function run_argle(uf)
        field = Field(grid, ComplexField())
        r2 = (field.x .- π) .^ 2 .+ (field.y .- π) .^ 2 .+ (field.z .- π) .^ 2
        field.ϕ .= exp.(-r2 ./ 0.5)
        normalize!(field)
        pot = PotentialExternalVelocity(field; uadv_function=uf, α=-4 * cD)
        p = GrossPitaevskiiParameters(; coeffΔ=cD, β=0.0, pot=pot)
        n = NumModelExternalVelocity(field, p, 0.01, 50, 1000)
        for _ in 1:50
            SuperfluidDynamics.timeStep!(n)
        end
        return abs.(field.ϕ), norm(field)
    end
    rho_x, nx = run_argle(((x, y, z) -> U0 * cos(x), f0, f0))
    rho_z, nz = run_argle((f0, f0, (x, y, z) -> U0 * cos(z)))
    @test nx ≈ nz rtol = 1e-12
    @test relerr(rho_z, permutedims(rho_x, (3, 2, 1))) < 1e-12
    # 2D path.
    g2 = Grid((32, 32), ((0.0, 2π), (0.0, 2π)))
    f2 = Field(g2, ComplexField())
    f2.ϕ .= exp.(-((g2.x .- π) .^ 2 .+ (g2.y .- π) .^ 2) ./ 0.5)
    normalize!(f2)
    pot2 = PotentialExternalVelocity(f2; uadv_function=((x, y) -> U0 * cos(x),
                                                        (x, y) -> 0.0),
                                     α=-4 * cD)
    n2 = NumModelExternalVelocity(f2, GrossPitaevskiiParameters(; coeffΔ=cD,
                                                               β=0.0, pot=pot2),
                                  0.01, 2, 100)
    SuperfluidDynamics.timeStep!(n2)
    @test all(isfinite.(real.(parent(f2.ϕ)))) && all(isfinite.(imag.(parent(f2.ϕ))))
end

@testset "BdG zero-mode filter: sweep calibration (small cases)" begin
    # Both ends of the `zero_ov` threshold at 24² (calibrated on a sweep, not here):
    function bdg_modes(N, L, β; γx=1.0, γy=1.0, vortex=false, nev=8, ncv=0)
        g = Grid((N, N), ((-L, L), (-L, L)))
        f = Field(g, ComplexField())
        pot = PotentialQuadratic(f; γx=γx, γy=γy)
        param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=β, Ω=0.0, pot=pot)
        @. f.ϕ = exp(-0.5 * (f.x^2 + f.y^2))
        normalize!(f)
        nit = 1500
        nimg = NumModelBackwardEuler(f, param, 0.05, nit, nit + 1; nkrylov=200, tolkrylov=1e-8)
        for _ in 1:nit
            SuperfluidDynamics.timeStep!(nimg)
        end
        if vortex
            EΩ, EΔ, Eβ, E = SuperfluidDynamics.energy(nimg)
            ξc = 1 / sqrt(2(-EΩ + EΔ + 2Eβ))
            @. f.ϕ = f.ϕ * hypot(f.x, f.y) / sqrt(hypot(f.x, f.y)^2 + 2ξc^2) *
                     cis(atan(f.y, f.x))
            normalize!(f)
            nv = NumModelBackwardEuler(f, param, 0.05, 800, 801; nkrylov=200, tolkrylov=1e-8)
            for _ in 1:800
                SuperfluidDynamics.timeStep!(nv)
            end
        end
        bdgp = BdGParameters(; coeffΔ=-0.5, β=β, pot=pot, Ω=0.0)
        nb = NumModelBdG(f, bdgp, 1, 1; nev=nev, ncv=ncv)
        nb.mu = SuperfluidDynamics.bdg_mu(nb)
        SuperfluidDynamics.timeStep!(nb)
        return nb.ωs, f
    end

    # (a) β = 50, 24², ncv by hand.
    ωs, _ = bdg_modes(24, 10.0, 50.0; nev=6, ncv=60)
    @test !isempty(ωs) && all(ω -> ω > 1e-3, ωs)
    kohn = argmin(abs.(ωs .- 1.0))
    @test abs(ωs[kohn] - 1.0) < 5e-2

    # (b) vortex, β = 200, 24².
    ωv, _ = bdg_modes(24, 10.0, 200.0; vortex=true, nev=6, ncv=60)
    @test !isempty(ωv) && all(ω -> ω > 0.05, ωv)
    @test count(ω -> ω < 2.0, ωv) >= 2
end

@testset "BdG anisotropic 2D harmonic oscillator: analytic spectrum (2D)" begin
    # H = -0.5 ∇² + 0.5 x² + 1.0 y² (PotentialQuadratic γx=1, γy=2) → ωx=1, ωy=√2.
    grid = Grid((20, 20), ((-6.0, 6.0), (-6.0, 6.0)))
    field = Field(grid, ComplexField())
    X = reshape(vec(field.x), :, 1); Y = reshape(vec(field.y), 1, :)
    ωx, ωy = 1.0, sqrt(2.0)
    field.ϕ .= exp.(-ωx * X.^2 / 2 .- ωy * Y.^2 / 2)
    field.ϕ ./= sqrt(sum(abs2.(parent(field.ϕ))) * grid.Δx * grid.Δy)

    pot = PotentialQuadratic(field; γx = ωx, γy = ωy^2)
    param = BdGParameters(coeffΔ=-0.5, β=0.0, pot=pot, Ω=0.0)
    n = NumModelBdG(field, param, 1, 1; nev=3)
    SuperfluidDynamics.timeStep!(n)

    # chemical potential = E00 = (ωx+ωy)/2
    @test n.mu ≈ (ωx + ωy) / 2 atol=1e-3
    @test length(n.ωs) == 3
    expected = [ωx, ωy, 2ωx]   # 1.0, √2, 2.0
    @test all(abs.(n.ωs .- expected) .< 1e-3)
    @test all(n.ωs .> 0)
    # symplectic normalization ‖u‖² - ‖v‖² = 1
    dv = grid.Δx * grid.Δy
    for j in eachindex(n.ωs)
        s = (sum(abs2, n.us[j]) - sum(abs2, n.vs[j])) * dv
        @test s ≈ 1.0 atol=1e-10
    end
end

# Full time steps on GPU arrays (NS + GP). Skipped without a CUDA device.
@testset "NS and GP time steps on GPU arrays match CPU" begin
    have_gpu = try
        using CUDA
        CUDA.ndevices() > 0
    catch
        false
    end
    if have_gpu
        using CUDA
        CUDA.device!(0)
        rel(a, b) = sqrt(sum(abs2, collect(parent(a)) .- parent(b))) /
                    sqrt(sum(abs2, parent(b)))

        for (dims, bounds, nd) in (((32, 32), ((-π, π), (-π, π)), 2),
                                   ((16, 16, 16), ((-π, π), (-π, π), (-π, π)), 3))
            fields = map((Array, CuArray)) do A
                f = Field(Grid(dims, bounds; array_type=A), ComplexField(); ndims=nd)
                taylor_green!(f)
                n = NumModelRK4Imp(f, NavierStokesParameters(; ν=0.01), 0.01, 5, 1)
                for _ in 1:5
                    SuperfluidDynamics.timeStep!(n)
                end
                f
            end
            CUDA.synchronize()
            for c in 1:nd
                @test rel(fields[2].u[c], fields[1].u[c]) < 1e-10
            end
        end

        res = map((Array, CuArray)) do A
            g = Grid((32, 32), ((-6, 6), (-6, 6)); array_type=A)
            f = Field(g, ComplexField())
            @. f.ϕ = exp(-0.5 * (f.x^2 + f.y^2)) * (1 + 0.1 * f.x)
            normalize!(f)
            param = GrossPitaevskiiParameters(coeffΔ=-0.5, β=10.0, Ω=0.0,
                                              pot=PotentialQuadratic(f, γx=1.0, γy=1.0))
            n = NumModelSplit2(f, param, 0.01, 20, 20)
            for _ in 1:20
                SuperfluidDynamics.timeStep!(n)
            end
            f
        end
        CUDA.synchronize()
        @test rel(res[2].ϕ, res[1].ϕ) < 1e-10
    else
        @info "No CUDA device: skipping GPU time-step tests"
    end
end

# Dealiasing bound on one rank.
@testset "ξmax_global is the (4/9)-rule bound of the FULL grid" begin
    for dims in ((48, 48), (48, 48, 48))
        g = Grid(dims, ntuple(_ -> (-2π, 2π), length(dims)))
        f = Field(g, ComplexField(); ndims=(length(dims) == 3 ? 3 : 1))
        p = SuperfluidDynamics.Plan(f)
        ξmax = SuperfluidDynamics.ξmax_global(p)
        # analytic: (4/9)·min_d (π/Δx_d)²  (fftfreq max = Nyquist)
        expected = (4 / 9) * minimum((π / g.Δ[d])^2 for d in 1:length(dims))
        @test ξmax ≈ expected rtol = 1e-12
        gx = SuperfluidDynamics.spectral_grid(p)
        sq = x -> x^2
        ξs = length(dims) == 3 ? (gx.x, gx.y, gx.z) : (gx.x, gx.y)
        @test ξmax ≈ (4 / 9) * minimum(maximum(sq, ξ) for ξ in ξs) rtol = 1e-12
    end
end

@testset "NSGP and GP-RK time steps on GPU arrays match CPU" begin
    have_gpu = try
        using CUDA
        CUDA.ndevices() > 0
    catch
        false
    end
    if have_gpu
        using CUDA
        CUDA.device!(0)
        rel(a, b) = sqrt(sum(abs2, collect(parent(a)) .- parent(b))) /
                    max(sqrt(sum(abs2, parent(b))), 1e-30)

        for dims in ((32, 32), (16, 16, 16))
            nd = length(dims)
            bounds = ntuple(_ -> (-8.0, 8.0), nd)
            res = map((Array, CuArray)) do A
                g = Grid(dims, bounds; array_type=A)
                fgp = Field(g, ComplexField(); ndims=nd)
                fns = Field(g, ComplexField(); ndims=nd)
                @. fgp.ϕ = tanh(sqrt(fgp.x^2 + fgp.y^2)) * exp(im * atan(fgp.y, fgp.x))
                p = NSGPParameters(; α=-0.02, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                                   Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.05,
                                   one_way=true)
                m = NumModelNSGP(fgp, fns, p, 0.002, 1, 1; stepper="RK2Imp")
                for _ in 1:3
                    SuperfluidDynamics.timeStep!(m)
                end
                fgp
            end
            CUDA.synchronize()
            @test rel(res[2].ϕ, res[1].ϕ) < 1e-10
        end

        res = map((Array, CuArray)) do A
            g = Grid((32, 32), ((-2π, 2π), (-2π, 2π)); array_type=A)
            f = Field(g, ComplexField())
            @. f.ϕ = exp(-0.5 * (f.x^2 + f.y^2)) * (1 + 0.2 * sin(2f.x) * sin(3f.y))
            normalize!(f)
            p = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=1.0,
                                          pot=PotentialZero(f))
            m = NumModelGPRK(f, p, 0.01, 1, 1)
            for _ in 1:5
                SuperfluidDynamics.timeStep!(m)
            end
            f
        end
        CUDA.synchronize()
        @test rel(res[2].ϕ, res[1].ϕ) < 1e-10
    else
        @info "No CUDA device: skipping NSGP/GP-RK GPU tests"
    end
end

@testset "Core discretization: Grid eltype/Float32, LinearAlgebra.norm, GradientField, AbstractPlan" begin
    using LinearAlgebra: LinearAlgebra
    g64 = Grid((8, 8), ((-1, 1), (-1, 1)))
    g32 = Grid((8, 8), ((-1, 1), (-1, 1)); FT=Float32)
    @test eltype(g64) === Float64
    @test eltype(g32) === Float32
    @test eltype(g32.x) === Float32
    @test typeof(g32.Δx) === Float32
    g3d32 = Grid((8, 8, 8), ((-1, 1), (-1, 1), (-1, 1)); FT=Float32)
    @test eltype(g3d32) === Float32
    @test eltype(g3d32.z) === Float32
    @test typeof(g3d32.Δz) === Float32

    @test SuperfluidDynamics.norm === LinearAlgebra.norm
    @test SuperfluidDynamics.normalize! === LinearAlgebra.normalize!

    f = Field(g64, ComplexField())
    f.ϕ .= 0.0
    normalize!(f)
    @test norm(f) == 0.0

    gf = GradientField(f)
    @test occursin("GradientField2D", repr(gf))
    gf_curl = GradientField(f; laplacian=false, vorticity=true)
    @test size(gf_curl.ω) == size(f.ϕ)
    @test_throws ArgumentError GradientField(f; laplacian=false, vorticity=false)

    @test SuperfluidDynamics.Plan(f) isa SuperfluidDynamics.AbstractPlan
    @test SuperfluidDynamics.Plan(f; t=FiniteDifferencePlan()) isa SuperfluidDynamics.AbstractPlan
    @test SuperfluidDynamics.Plan(f; t=CompactPlan()) isa SuperfluidDynamics.AbstractPlan
end

@testset "FD derivatives: 3D rotation non-cubic and orders 2,4,6,8" begin
    grid = Grid((24, 20, 28), ((-4, 4), (-5, 5), (-3, 3)))
    field = Field(grid, ComplexField())
    X = reshape(vec(field.x), :, 1, 1)
    Y = reshape(vec(field.y), 1, :, 1)
    kx, ky, kz = set_mode_3d!(field, 1, 1, 1)
    gf = GradientField(field; rotation=true)
    plan = Plan(field; t=FiniteDifferencePlan())
    SuperfluidDynamics.computeDerivatives!(gf, plan, field.ϕ)
    ϕ = field.ϕ
    @test relerr(gf.dx,  1im * kx * ϕ) < 1e-2
    @test relerr(gf.dy,  1im * ky * ϕ) < 1e-2
    @test relerr(gf.dz,  1im * kz * ϕ) < 1e-2
    @test relerr(gf.ddx, -kx^2 * ϕ)    < 1e-2
    @test relerr(gf.ddy, -ky^2 * ϕ)    < 1e-2
    @test relerr(gf.ddz, -kz^2 * ϕ)    < 1e-2
    @test relerr(gf.rx,  Y .* gf.dx)   < 1e-2
    @test relerr(gf.ry, -X .* gf.dy)   < 1e-2

    # Direct FD helpers at orders 2, 4, 6, 8 in 2D and 3D
    n = 64; L = 2π; Δ = L / n
    coords = collect(LinRange(0.0, L, n + 1)[1:n])
    k = 2.0
    u2 = reshape(sin.(k .* coords), n, 1) .* ones(1, 8)
    du2 = similar(u2); ddu2 = similar(u2)
    u3 = reshape(sin.(k .* coords), n, 1, 1) .* ones(1, 4, 4)
    du3 = similar(u3); ddu3 = similar(u3)
    ex2 = reshape(k .* cos.(k .* coords), n, 1) .* ones(1, 8)
    eex2 = reshape(-k^2 .* sin.(k .* coords), n, 1) .* ones(1, 8)
    ex3 = reshape(k .* cos.(k .* coords), n, 1, 1) .* ones(1, 4, 4)
    eex3 = reshape(-k^2 .* sin.(k .* coords), n, 1, 1) .* ones(1, 4, 4)
    for (ord, tol) in ((2, 1e-2), (4, 1e-4), (6, 1e-4), (8, 1e-4))
        for fn! in (SuperfluidDynamics.computedxddx!, SuperfluidDynamics.computedyddy!)
            fn!(u2, du2, ddu2, Δ; order=ord)
            @test relerr(du2, ex2)   < tol
            @test relerr(ddu2, eex2) < tol
        end
        for fn! in (SuperfluidDynamics.computedxddx!, SuperfluidDynamics.computedyddy!, SuperfluidDynamics.computedzddz!)
            fn!(u3, du3, ddu3, Δ; order=ord)
            @test relerr(du3, ex3)   < tol
            @test relerr(ddu3, eex3) < tol
        end
    end
    @test_throws ArgumentError SuperfluidDynamics.computedxddx!(u2, du2, ddu2, Δ; order=3)
end

@testset "GP Crank-Nicolson: Newton convergence & real-time CN/QuasiNewtonT" begin
    # Imaginary-time CN Newton convergence with fixed prodA (0.5 * Anl)
    g = Grid((32, 32), ((-6.0, 6.0), (-6.0, 6.0)))
    f = Field(g, ComplexField())
    @. f.ϕ = exp(-0.5 * (f.x^2 + f.y^2)); normalize!(f)
    pot = PotentialQuadratic(f; γx=1.0, γy=1.0)
    p = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=100.0, Ω=0.0, pot=pot)
    m = NumModelCrankNicolson(f, p, 0.05, 1, 100; nnewton=20, tolnewton=1e-10)
    nk = SuperfluidDynamics.timeStep!(m)
    @test nk < 50
    @test norm(f) ≈ 1.0 atol = 1e-12

    # Real-time CrankNicolsonT and CrankNicolsonQuasiNewtonT: conservation & 2nd-order convergence
    grid = Grid((32, 32), ((-π, π), (-π, π)))
    T = 0.2
    for ModelT in (NumModelCrankNicolsonT, NumModelCrankNicolsonQuasiNewtonT)
        function run_cnt(nsteps)
            fc = Field(grid, ComplexField())
            X = reshape(vec(fc.x), :, 1); Y = reshape(vec(fc.y), 1, :)
            @. fc.ϕ = (1 + 0.25 * cos(X) + 0.15 * sin(2Y)) * exp(1im * X)
            normalize!(fc)
            pc = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=10.0, Ω=0.0, pot=PotentialZero(fc))
            mc = ModelT(fc, pc, T / nsteps, nsteps, 10 * nsteps;
                        nnewton=30, tolnewton=1e-10, tolkrylov=1e-11, nkrylov=100)
            m0 = norm(fc)
            e0 = SuperfluidDynamics.energy(mc)[4]
            for _ in 1:nsteps
                SuperfluidDynamics.timeStep!(mc)
            end
            m1 = norm(fc)
            e1 = SuperfluidDynamics.energy(mc)[4]
            return copy(parent(fc.ϕ)), abs(m1 - m0) / m0, abs(e1 - e0) / abs(e0)
        end
        s1, dm1, de1 = run_cnt(16)
        s2, dm2, de2 = run_cnt(32)
        s3, dm3, de3 = run_cnt(64)
        @test dm3 < 1e-8
        @test de3 < 1e-5
        d1 = sqrt(sum(abs2, s1 .- s2))
        d2 = sqrt(sum(abs2, s2 .- s3))
        @test 1.85 < log2(d1 / d2) < 2.15
    end
end

@testset "GP Split2: 2nd-order convergence with rotation Ω ≠ 0" begin
    function run_s2_rot(nsteps)
        g = Grid((32, 32), ((-6.0, 6.0), (-6.0, 6.0)))
        f = Field(g, ComplexField())
        @. f.ϕ = exp(-0.5 * ((f.x - 0.5)^2 + (f.y + 0.3)^2))
        normalize!(f)
        pot = PotentialQuadratic(f; γx=1.0, γy=1.0)
        p = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=10.0, Ω=0.5, pot=pot)
        m = NumModelSplit2(f, p, 0.2 / nsteps, nsteps, 1000)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(m)
        end
        return copy(parent(f.ϕ)), norm(f)
    end
    s1, m1 = run_s2_rot(10)
    s2, m2 = run_s2_rot(20)
    s3, m3 = run_s2_rot(40)
    d1 = sqrt(sum(abs2, s1 .- s2))
    d2 = sqrt(sum(abs2, s2 .- s3))
    @test 1.85 < log2(d1 / d2) < 2.15
    @test abs(m3 - 1.0) < 1e-12
end

@testset "ARGLE 3D external velocity: non-cubic grid" begin
    g = Grid((20, 16, 24), ((0.0, 2π), (0.0, 2π), (0.0, 2π)))
    f = Field(g, ComplexField())
    @. f.ϕ = exp(-((f.x - π)^2 + (f.y - π)^2 + (f.z - π)^2) / 0.5)
    normalize!(f)
    pot = PotentialExternalVelocity(f; α=2.0)
    p = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=1.0, pot=pot)
    n = NumModelExternalVelocity(f, p, 0.01, 3, 100)
    for _ in 1:3
        SuperfluidDynamics.timeStep!(n)
    end
    @test all(isfinite, parent(f.ϕ))
    @test norm(f) > 0
end

@testset "BdG rotating interacting (Kohn theorem) and CompactPlan" begin
    # Kohn's theorem: dipole modes in an isotropic harmonic trap must be 1 ± Ω
    g = Grid((24, 24), ((-8.0, 8.0), (-8.0, 8.0)))
    f = Field(g, ComplexField())
    @. f.ϕ = exp(-0.5 * (f.x^2 + f.y^2)); normalize!(f)
    pot = PotentialQuadratic(f; γx=1.0, γy=1.0)
    β, Ω = 50.0, 0.3
    param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=β, Ω=Ω, pot=pot)
    nimg = NumModelBackwardEuler(f, param, 0.05, 800, 10000; nkrylov=200, tolkrylov=1e-10)
    for _ in 1:800
        SuperfluidDynamics.timeStep!(nimg)
    end
    nb = NumModelBdG(f, BdGParameters(; coeffΔ=-0.5, β=β, pot=pot, Ω=Ω), 1, 1; nev=6, ncv=60)
    SuperfluidDynamics.timeStep!(nb)
    @test minimum(abs.(nb.ωs .- (1.0 - Ω))) < 2e-2
    @test minimum(abs.(nb.ωs .- (1.0 + Ω))) < 2e-2
    out = [similar(f.ϕ), similar(f.ϕ)]
    u = similar(f.ϕ); v = similar(f.ϕ)
    for j in eachindex(nb.ωs)
        copyto!(parent(u), nb.us[j]); copyto!(parent(v), nb.vs[j])
        SuperfluidDynamics.bdg_apply!(nb, out, u, v)
        r1 = sqrt(sum(abs2, parent(out[1]) .- nb.ωs[j] .* parent(u)))
        r2 = sqrt(sum(abs2, parent(out[2]) .- nb.ωs[j] .* parent(v)))
        @test r1 < 1e-8
        @test r2 < 1e-8
    end

    # BdG with CompactPlan on anisotropic harmonic oscillator
    ga = Grid((24, 24), ((-6.0, 6.0), (-6.0, 6.0)))
    fa = Field(ga, ComplexField())
    ωx, ωy = 1.0, sqrt(2.0)
    X = reshape(vec(fa.x), :, 1); Y = reshape(vec(fa.y), 1, :)
    fa.ϕ .= exp.(-ωx * X.^2 / 2 .- ωy * Y.^2 / 2)
    normalize!(fa)
    pota = PotentialQuadratic(fa; γx=ωx, γy=ωy^2)
    nc = NumModelBdG(fa, BdGParameters(; coeffΔ=-0.5, β=0.0, pot=pota, Ω=0.0), 1, 1;
                     nev=3, plantype=CompactPlan())
    SuperfluidDynamics.timeStep!(nc)
    @test length(nc.ωs) == 3
    @test all(abs.(nc.ωs .- [ωx, ωy, 2ωx]) .< 2e-2)
end

@testset "NS IFRK4 convergence order with viscosity ν > 0" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    Lx, Ly = grid.Lx, grid.Ly
    kx1, ky = 2π / Lx, 2π / Ly; kx2 = 4π / Lx
    X = reshape(vec(grid.x), :, 1); Y = reshape(vec(grid.y), 1, :)
    ux0 = sin.(kx1 * X) .* cos.(ky * Y) + sin.(kx2 * X) .* cos.(ky * Y)
    uy0 = -(kx1 / ky) .* cos.(kx1 * X) .* sin.(ky * Y) - (kx2 / ky) .* cos.(kx2 * X) .* sin.(ky * Y)
    T = 0.1; ν = 0.05
    function run_ns_visc(nsteps)
        f = Field(grid, ComplexField(); ndims=2)
        n = NumModelRK4Imp(f, NavierStokesParameters(; ν=ν), T / nsteps, nsteps, 1000)
        f.ux .= ux0; f.uy .= uy0
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(n)
        end
        return [copy(parent(f.ux)), copy(parent(f.uy))]
    end
    ref = run_ns_visc(1000)
    e1 = run_ns_visc(4); e2 = run_ns_visc(8); e3 = run_ns_visc(16)
    nrm_ns(e) = sqrt(sum(abs2, e[1] .- ref[1]) + sum(abs2, e[2] .- ref[2]))
    o1 = log2(nrm_ns(e1) / nrm_ns(e2))
    o2 = log2(nrm_ns(e2) / nrm_ns(e3))
    @test 3.8 < o1 < 4.2
    @test 3.8 < o2 < 4.2
end

@testset "NSGP viscous convergence order (RK2Imp and RK4Imp)" begin
    grid = Grid((32, 32), ((-4, 4), (-4, 4)))
    X = reshape(vec(grid.x), :, 1); Y = reshape(vec(grid.y), 1, :)
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    # Smooth periodic 4-vortex lattice + divergence-free normal velocity
    ϕ0 = cos.(kx .* X) .+ 1im .* cos.(ky .* Y) .+ 0.2 .* sin.(2kx .* X)
    ux0 = 1.5 .* sin.(ky .* Y) .* cos.(kx .* X) .+ 0.8 .* sin.(2ky .* Y) .* cos.(kx .* X)
    uy0 = -1.5 .* cos.(ky .* Y) .* sin.(kx .* X) .- 0.4 .* cos.(2ky .* Y) .* sin.(kx .* X)
    p = NSGPParameters(; α=-0.02, ν=0.05, β=1.0, ρn=0.5, ρs=0.5,
                       Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.05)
    T = 0.04
    function run_nsgp(stepper, nsteps)
        fgp = Field(grid, ComplexField(); ndims=2)
        fns = Field(grid, ComplexField(); ndims=2)
        fgp.ϕ .= ϕ0; fns.ux .= ux0; fns.uy .= uy0
        m = NumModelNSGP(fgp, fns, p, T / nsteps, nsteps, 1000; stepper=stepper)
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(m)
        end
        return copy(parent(fgp.ϕ)), copy(parent(fns.ux)), copy(parent(fns.uy))
    end
    ref = run_nsgp("RK4Imp", 256)
    err_nsgp(s) = sqrt(sum(abs2, s[1] .- ref[1]) + sum(abs2, s[2] .- ref[2]) + sum(abs2, s[3] .- ref[3]))
    e2_4 = err_nsgp(run_nsgp("RK2Imp", 4))
    e2_8 = err_nsgp(run_nsgp("RK2Imp", 8))
    e2_16 = err_nsgp(run_nsgp("RK2Imp", 16))
    @test 1.8 < log2(e2_4 / e2_8) < 2.2
    @test 1.8 < log2(e2_8 / e2_16) < 2.2
    e4_4 = err_nsgp(run_nsgp("RK4Imp", 4))
    e4_8 = err_nsgp(run_nsgp("RK4Imp", 8))
    e4_16 = err_nsgp(run_nsgp("RK4Imp", 16))
    @test 3.8 < log2(e4_4 / e4_8) < 4.2
    @test 3.8 < log2(e4_8 / e4_16) < 4.2
end

@testset "HVBK RK2 non-aliasing and 2nd-order convergence" begin
    grid = Grid((32, 24), ((-4, 4), (-5, 5)))
    kx = 2π / grid.Lx; ky = 2π / grid.Ly
    X = reshape(vec(grid.x), :, 1); Y = reshape(vec(grid.y), 1, :)
    unx0 = sin.(ky .* Y) .* cos.(kx .* X) .+ 0.2 .* sin.(2ky .* Y) .* cos.(kx .* X)
    uny0 = -(kx / ky) .* cos.(ky .* Y) .* sin.(kx .* X) .- 0.2 .* (kx / (2ky)) .* cos.(2ky .* Y) .* sin.(kx .* X)
    usx0 = 0.7 .* cos.(ky .* Y) .* sin.(kx .* X)
    usy0 = -0.7 .* (kx / ky) .* sin.(ky .* Y) .* cos.(kx .* X)
    p = HVBKParameters(; ν=0.05, νs=0.01, rb=1.5, ρn=1.0, ρs=1.0)
    T = 0.08
    function run_hvbk(nsteps)
        fn = Field(grid, ComplexField(); ndims=2)
        fs = Field(grid, ComplexField(); ndims=2)
        fn.ux .= unx0; fn.uy .= uny0; fs.ux .= usx0; fs.uy .= usy0
        m = NumModelHVBK(fn, fs, p, T / nsteps, nsteps, 1000; stepper="RK2")
        for _ in 1:nsteps
            SuperfluidDynamics.timeStep!(m)
        end
        @test m.un_hat[1] !== m.stage[1]
        @test m.us_hat[1] !== m.stage_s[1]
        return copy(parent(fn.ux)), copy(parent(fn.uy)), copy(parent(fs.ux)), copy(parent(fs.uy))
    end
    ref = run_hvbk(512)
    err_h(s) = sqrt(sum(i -> sum(abs2, s[i] .- ref[i]), 1:4))
    o1 = log2(err_h(run_hvbk(8)) / err_h(run_hvbk(16)))
    o2 = log2(err_h(run_hvbk(16)) / err_h(run_hvbk(32)))
    @test 1.8 < o1 < 2.2
    @test 1.8 < o2 < 2.2
end

@testset "Initializers (InitThomasFermi, InitExternalVelocity) and Writers (HDF5/VTK)" begin
    # 2D and 3D anisotropic Thomas-Fermi
    g2 = Grid((32, 32), ((-6.0, 6.0), (-6.0, 6.0)))
    f2 = Field(g2, ComplexField())
    β, γx, γy = 100.0, 1.0, 4.0
    initField!(InitThomasFermi(f2, β; γx=γx, γy=γy))
    @test norm(f2) ≈ 1.0 atol = 1e-12
    ρ0_2 = sqrt(4 * β * sqrt(γx * γy) / π)
    X2 = reshape(vec(f2.x), :, 1); Y2 = reshape(vec(f2.y), 1, :)
    idx0 = argmin(abs.(g2.x)); idy0 = argmin(abs.(g2.y))
    @test g2.x[idx0] == 0.0 && g2.y[idy0] == 0.0
    c2 = abs2(parent(f2.ϕ)[idx0, idy0]) / ρ0_2
    expected2 = max.(0.0, ρ0_2 .- (γx .* X2.^2 .+ γy .* Y2.^2)) .* c2
    @test maximum(abs.(abs2.(parent(f2.ϕ)) .- expected2)) < 1e-12

    g3 = Grid((16, 16, 16), ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)))
    f3 = Field(g3, ComplexField())
    γz = 2.0
    initField!(InitThomasFermi(f3, β; γx=γx, γy=γy, γz=γz))
    @test norm(f3) ≈ 1.0 atol = 1e-12
    @test occursin("InitThomasFermi", repr(InitThomasFermi(f3, β)))

    # InitExternalVelocity on a grid containing points where λ² + (μ ± 0.7)² ≈ 0
    g_ev = Grid((16, 16), ((0.0, 2π), (0.0, 2π)))
    f_ev = Field(g_ev, ComplexField())
    initField!(InitExternalVelocity(f_ev, -0.05, 40.0))
    @test all(isfinite, parent(f_ev.ϕ))
    g_ev3 = Grid((16, 16, 16), ((0.0, 2π), (0.0, 2π), (0.0, 2π)))
    f_ev3 = Field(g_ev3, ComplexField())
    initField!(InitExternalVelocity(f_ev3, -0.05, 40.0))
    @test all(isfinite, parent(f_ev3.ϕ))

    # WriterSave round-trip (CPU: ComplexField, RealField, vector ndims=2)
    mktempdir() do dir
        fc = Field(g2, ComplexField())
        @. fc.ϕ = (1.0 + 0.5im) * exp(-(fc.x^2 + fc.y^2) / 4)
        wc = WriterSave(fc)
        write!(wc; prefix=joinpath(dir, "c"), istep=1)
        fc2 = Field(g2, ComplexField()); fc2.ϕ .= 0
        read!(WriterSave(fc2); prefix=joinpath(dir, "c"), istep=1)
        @test parent(fc2.ϕ) ≈ parent(fc.ϕ)

        fr = Field(g2, RealField())
        @. fr.ϕ = sin(fr.x) * cos(fr.y)
        write!(WriterSave(fr); prefix=joinpath(dir, "r"), istep=1)
        fr2 = Field(g2, RealField()); fr2.ϕ .= 0
        read!(WriterSave(fr2); prefix=joinpath(dir, "r"), istep=1)
        @test parent(fr2.ϕ) ≈ parent(fr.ϕ)

        fv = Field(g2, ComplexField(); ndims=2)
        @. fv.ux = cos(fv.x); @. fv.uy = sin(fv.y)
        write!(WriterSave(fv); prefix=joinpath(dir, "v"), istep=1)
        fv2 = Field(g2, ComplexField(); ndims=2); fv2.ux .= 0; fv2.uy .= 0
        read!(WriterSave(fv2); prefix=joinpath(dir, "v"), istep=1)
        @test real.(parent(fv2.ux)) ≈ real.(parent(fv.ux))
        @test real.(parent(fv2.uy)) ≈ real.(parent(fv.uy))
    end

    # GPU WriterSave & WriterVTK (when CUDA available)
    have_gpu_io = try
        using CUDA
        CUDA.ndevices() > 0
    catch
        false
    end
    if have_gpu_io
        using CUDA
        CUDA.device!(0)
        mktempdir() do dir
            gg2 = Grid((16, 16), ((-2, 2), (-2, 2)); array_type=CuArray)
            fg2 = Field(gg2, ComplexField())
            fg2.ϕ .= exp.(1im .* (fg2.x .+ fg2.y))
            write!(WriterSave(fg2); prefix=joinpath(dir, "gpuc"), istep=0)
            fg2_out = Field(gg2, ComplexField()); fg2_out.ϕ .= 0
            read!(WriterSave(fg2_out); prefix=joinpath(dir, "gpuc"), istep=0)
            @test Array(parent(fg2_out.ϕ)) ≈ Array(parent(fg2.ϕ))

            write!(WriterVTK(fg2, joinpath(dir, "g2.pvd")); prefix=joinpath(dir, "vtk2"), istep=0)
            @test isfile(joinpath(dir, "g2.pvd"))

            fg2v = Field(gg2, ComplexField(); ndims=2)
            fg2v.ux .= sin.(fg2v.x); fg2v.uy .= cos.(fg2v.y)
            write!(WriterVTK(fg2v, joinpath(dir, "g2v.pvd")); prefix=joinpath(dir, "vtk2v"), istep=0)
            @test isfile(joinpath(dir, "g2v.pvd"))

            gg3 = Grid((8, 8, 8), ((-2, 2), (-2, 2), (-2, 2)); array_type=CuArray)
            fg3 = Field(gg3, ComplexField())
            fg3.ϕ .= exp.(1im .* (fg3.x .+ fg3.y .+ fg3.z))
            write!(WriterVTK(fg3, joinpath(dir, "g3.pvd")); prefix=joinpath(dir, "vtk3"), istep=0)
            @test isfile(joinpath(dir, "g3.pvd"))

            fg3v = Field(gg3, ComplexField(); ndims=3)
            fg3v.ux .= sin.(fg3v.x); fg3v.uy .= cos.(fg3v.y); fg3v.uz .= 0
            write!(WriterVTK(fg3v, joinpath(dir, "g3v.pvd")); prefix=joinpath(dir, "vtk3v"), istep=0)
            @test isfile(joinpath(dir, "g3v.pvd"))
        end
    end
end

@testset "FiniteDifferencePlan(order) in 2D and 3D" begin
    @test_throws ArgumentError FiniteDifferencePlan(; order=3)

    g2 = Grid((32, 32), ((0, 2π), (0, 2π)))
    f2 = Field(g2, ComplexField())
    @. f2.ϕ = sin(2 * f2.x) * cos(f2.y)
    gf2 = GradientField(f2)
    errs2 = Float64[]
    for o in (2, 4, 6, 8)
        p2 = Plan(f2; t=FiniteDifferencePlan(; order=o))
        @test p2.order == o
        SuperfluidDynamics.computeDerivatives!(gf2, p2, f2.ϕ)
        exact_dx = @. 2 * cos(2 * f2.x) * cos(f2.y)
        push!(errs2, maximum(abs.(parent(gf2.dx) .- exact_dx)))
    end
    @test errs2[2] < errs2[1] * 0.1
    @test errs2[3] < errs2[2] * 0.1
    @test errs2[4] < errs2[3] * 0.1

    g3 = Grid((24, 24, 24), ((0, 2π), (0, 2π), (0, 2π)))
    f3 = Field(g3, ComplexField())
    @. f3.ϕ = sin(f3.x) * cos(f3.y) * sin(2 * f3.z)
    gf3 = GradientField(f3)
    errs3 = Float64[]
    for o in (2, 4, 6, 8)
        p3 = Plan(f3; t=FiniteDifferencePlan(o))
        @test p3.order == o
        SuperfluidDynamics.computeDerivatives!(gf3, p3, f3.ϕ)
        exact_ddz = @. -4 * sin(f3.x) * cos(f3.y) * sin(2 * f3.z)
        push!(errs3, maximum(abs.(parent(gf3.ddz) .- exact_ddz)))
    end
    @test errs3[2] < errs3[1] * 0.1
    @test errs3[3] < errs3[2] * 0.1
    @test errs3[4] < errs3[3] * 0.1
end

@testset "NumModelGPRK with CompactPlan and FiniteDifferencePlan" begin
    g = Grid((32, 32), ((-π, π), (-π, π)))
    f0 = Field(g, ComplexField())
    param0 = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=1.0, pot=PotentialZero(f0))
    @test_throws ArgumentError NumModelGPRK(f0, param0, 1e-3, 1, 1;
                                            filter=:product, plantype=CompactPlan())
    @test_throws ArgumentError NumModelGPRK(f0, param0, 1e-3, 1, 1;
                                            filter=:solution, plantype=FiniteDifferencePlan())

    for pt in (CompactPlan(), FiniteDifferencePlan(; order=6))
        f = Field(g, ComplexField())
        @. f.ϕ = exp(im * (f.x + f.y))
        param = GrossPitaevskiiParameters(; coeffΔ=-0.5, β=0.0, Ω=0.0, pot=PotentialZero(f))
        m = NumModelGPRK(f, param, 1e-3, 10, 100; stepper="RK4", filter=:none, plantype=pt)
        n0 = norm(f)
        for _ in 1:10
            SuperfluidDynamics.timeStep!(m)
        end
        @test norm(f) ≈ n0 rtol = 1e-8
        @test all(isfinite, parent(f.ϕ))
    end
end

@testset "Two-fluid dual backups in solve! (NSGP and HVBK)" begin
    g = Grid((16, 16), ((-4.0, 4.0), (-4.0, 4.0)))
    kx = 2π / g.Lx; ky = 2π / g.Ly

    mktempdir() do dir
        cd(dir) do
            fgp = Field(g, ComplexField())
            fns = Field(g, ComplexField(); ndims=2)
            @. fgp.ϕ = exp(-0.5 * (fgp.x^2 + fgp.y^2))
            @. fns.ux = 0.2 * sin(kx * fns.x) * cos(ky * fns.y)
            @. fns.uy = -0.2 * (kx / ky) * cos(kx * fns.x) * sin(ky * fns.y)
            p_nsgp = NSGPParameters(; α=-0.02, ν=0.01, β=1.0, ρn=0.5, ρs=0.5,
                                    Btab=0.4, Bptab=0.1, ξ=1.0, ε2=0.05)
            m_nsgp = NumModelNSGP(fgp, fns, p_nsgp, 1e-3, 1, 1)
            solve!(m_nsgp; plot=false)
            @test isfile("res-1.h5")
            @test isfile("res_gp-1.h5")
            @test isfile("GPS.pvd")
            @test isfile("GPS_gp.pvd")
        end
    end

    mktempdir() do dir
        cd(dir) do
            fn = Field(g, ComplexField(); ndims=2)
            fs = Field(g, ComplexField(); ndims=2)
            @. fn.ux = sin(kx * fn.x) * cos(ky * fn.y)
            @. fn.uy = -(kx / ky) * cos(kx * fn.x) * sin(ky * fn.y)
            @. fs.ux = 0.5 * sin(kx * fs.x) * cos(ky * fs.y)
            @. fs.uy = -0.5 * (kx / ky) * cos(kx * fs.x) * sin(ky * fs.y)
            p_hvbk = HVBKParameters(; ν=0.01, νs=0.001, rb=1.0, ρn=1.0, ρs=1.0)
            m_hvbk = NumModelHVBK(fn, fs, p_hvbk, 1e-3, 1, 1)
            solve!(m_hvbk; plot=false)
            @test isfile("res-1.h5")
            @test isfile("res_s-1.h5")
            @test isfile("GPS.pvd")
            @test isfile("GPS_s.pvd")
        end
    end
end

@testset "NSGP Float32 precision preservation (2D and 3D)" begin
    for dims in ((16, 16), (8, 8, 8))
        nd = length(dims)
        bounds = ntuple(_ -> (-4.0f0, 4.0f0), nd)
        g = Grid(dims, bounds; FT=Float32)
        fgp = Field(g, ComplexField())
        fns = Field(g, ComplexField(); ndims=nd)
        @. fgp.ϕ = ComplexF32(exp(-0.5f0 * (fgp.x^2 + fgp.y^2)))
        @. fns.ux = 0.1f0 * sin(fgp.x) * cos(fgp.y)
        @. fns.uy = -0.1f0 * cos(fgp.x) * sin(fgp.y)
        if nd == 3
            @. fns.uz = 0.0f0
        end
        p = NSGPParameters(; α=-0.02f0, ν=0.01f0, β=1.0f0, ρn=0.5f0, ρs=0.5f0,
                           Btab=0.4f0, Bptab=0.1f0, ξ=1.0f0, ε2=0.05f0)
        m = NumModelNSGP(fgp, fns, p, 1f-3, 2, 100; stepper="RK2Imp")
        for _ in 1:2
            SuperfluidDynamics.timeStep!(m)
        end
        @test eltype(parent(fgp.ϕ)) === ComplexF32
        @test eltype(parent(fns.ux)) === ComplexF32
        @test eltype(parent(m.uadv_phys[1])) === ComplexF32
        @test all(isfinite, parent(fgp.ϕ))
        @test all(isfinite, parent(fns.ux))
    end
end

@testset "BdG on GPU arrays matches CPU" begin
    have_gpu_bdg = try
        using CUDA
        CUDA.ndevices() > 0
    catch
        false
    end
    if have_gpu_bdg
        using CUDA
        CUDA.device!(0)
        ωx, ωy = 1.0, sqrt(2.0)
        res = map((Array, CuArray)) do A
            g = Grid((20, 20), ((-6.0, 6.0), (-6.0, 6.0)); array_type=A)
            f = Field(g, ComplexField())
            @. f.ϕ = exp(-ωx * f.x^2 / 2 - ωy * f.y^2 / 2)
            normalize!(f)
            pot = PotentialQuadratic(f; γx=ωx, γy=ωy^2)
            param = BdGParameters(; coeffΔ=-0.5, β=0.0, pot=pot, Ω=0.0)
            nb = NumModelBdG(f, param, 1, 1; nev=3)
            SuperfluidDynamics.timeStep!(nb)
            nb.ωs
        end
        CUDA.synchronize()
        @test length(res[2]) == 3
        @test maximum(abs.(res[2] .- res[1])) < 1e-10
        @test all(abs.(res[2] .- [ωx, ωy, 2ωx]) .< 1e-2)
    else
        @info "No CUDA device: skipping BdG GPU test"
    end
end
