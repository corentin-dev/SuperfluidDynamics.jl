mutable struct NumModelSplit1{F,P,Plan} <: AbstractNumModel{F,P,Plan}
    f::F
    gf::Any
    param::P
    Δt::Real
    niter::Integer
    freqbckp::Integer
    plan::Plan
    writers::AbstractWriterCollection{F}
end

"""
$(TYPEDSIGNATURES)

Returns a first order operator splitting scheme numerical model (only FFT).

# Detail

Each step applies the two flows of the equation over the full time step:

- the linear flow ``exp(i Δt (-coeffΔ ∇² + Ω L_z))``, computed in Fourier space
  direction by direction (no linear system is solved);
- the nonlinear flow ``exp(-i (V + β |ϕ|²) Δt)``, in physical space.

# No dealiasing

Neither flow is dealiased: no 2/3-rule filter, no padding, nothing applied to the
state after the step. This matches the time-splitting schemes of the reference GPS
implementation, which are called without its `flag_cutoff`; the package filters
elsewhere (`NumModelGPRK(filter = …)`, and the Navier-Stokes and HVBK models), just
not here. `NumModelGPRK(filter = …)` provides a filtered scheme.

# Example

```jldoctest
julia> param = GrossPitaevskiiParameters(β = 1000, Ω = 0.8, pot = PotentialZero(field));
julia> nummodel = NumModelSplit1(field, param, 0.01, 1000, 100)
Splitting Order 1
  ├───────  time step: 0.01
  └──────────── solve: number of iterations 1000, backup frequency 100
```
"""
function NumModelSplit1(f::AbstractField, param::AbstractParameters,
                        Δt::Real, niter::Integer, freqbckp::Integer)
    gf = GradientField(f; rotation=true)
    plan = Plan(f)
    writer = WriterVTK(f)
    saver = WriterSave(f)
    writers = WriterCollection([writer, saver])
    return NumModelSplit1{typeof(f),typeof(param),typeof(plan)}(f, gf, param,
                                                                Δt, niter, freqbckp,
                                                                plan,
                                                                writers)
end

function Base.show(io::IO, n::NumModelSplit1)
    return print(io,
                 "Splitting Order 1\n",
                 "  ├───────  time step: $(n.Δt)\n",
                 "  └──────────── solve: number of iterations $(n.niter), backup frequency $(n.freqbckp)")
end

function timeStep!(n::NumModelSplit1)
    solveLapRot!(n, n.Δt)
    solveNL!(n, n.Δt)
    return 1
end

mutable struct NumModelSplit2{F,P,Plan} <: AbstractNumModel{F,P,Plan}
    f::F
    gf::Any
    param::P
    Δt::Real
    niter::Integer
    freqbckp::Integer
    plan::Plan
    writers::AbstractWriterCollection{F}
end

"""
$(TYPEDSIGNATURES)

Returns a second order Strang splitting scheme numerical model (only FFT).

# Detail

Each step applies the linear flow over ``Δt/2``, then the nonlinear
flow over ``Δt``, then the linear flow over ``Δt/2`` again. The linear
flow ``exp(i Δt (-coeffΔ ∇² + Ω L_z))`` is computed in Fourier space direction
by direction (no linear system is solved), and the nonlinear flow
``exp(-i (V + β |ϕ|²) Δt)`` is applied in physical space.

# No dealiasing

Same as [`NumModelSplit1`](@ref): nothing is dealiased, by design and to stay
faithful to the reference GPS time-splitting schemes. Filtering is available in
`NumModelGPRK(filter = :product | :solution | :none)`.

# Example

```jldoctest
julia> param = GrossPitaevskiiParameters(β = 1000, Ω = 0.8, pot = PotentialZero(field));
julia> nummodel = NumModelSplit2(field, param, 0.01, 1000, 100)
Splitting Order 2
  ├───────  time step: 0.01
  └──────────── solve: number of iterations 1000, backup frequency 100
```
"""
function NumModelSplit2(f::AbstractField, param::AbstractParameters,
                        Δt::Real, niter::Integer, freqbckp::Integer)
    gf = GradientField(f; rotation=true)
    plan = Plan(f)
    writer = WriterVTK(f)
    saver = WriterSave(f)
    writers = WriterCollection([writer, saver])
    return NumModelSplit2{typeof(f),typeof(param),typeof(plan)}(f, gf, param,
                                                                Δt, niter, freqbckp,
                                                                plan,
                                                                writers)
end

function Base.show(io::IO, n::NumModelSplit2)
    return print(io,
                 "Splitting Order 2\n",
                 "  ├───────  time step: $(n.Δt)\n",
                 "  └──────────── solve: number of iterations $(n.niter), backup frequency $(n.freqbckp)")
end

function timeStep!(n::NumModelSplit2)
    solveLapRot!(n, n.Δt * 0.5; reverse=false)
    solveNL!(n, n.Δt)
    solveLapRot!(n, n.Δt * 0.5; reverse=true)
    return 2
end

function solveLapRot!(n::AbstractNumModel{F}, Δtl; reverse::Bool=false) where {F<:AbstractField2D}
    # field
    ϕ = n.f.ϕ
    # parameters
    coeffΔ, Ω = n.param.coeffΔ, n.param.Ω
    # temporary fields
    ϕxthat = n.plan.ϕx_hat
    ϕythat = n.plan.ϕy_hat
    if !reverse
        # FFT x
        x, y, ξx, ξy = grid_x(n.plan)
        mul_x!(ϕxthat, n.plan, ϕ)
        @. ϕxthat = exp(im * (coeffΔ * ξx^2 - Ω * y * ξx) * Δtl) * ϕxthat
        ldiv_x!(ϕ, n.plan, ϕxthat)
        # FFT y
        x, y, ξx, ξy = grid_y(n.plan)
        mul_y!(ϕythat, n.plan, ϕ)
        @. ϕythat = exp(im * (coeffΔ * ξy^2 + Ω * x * ξy) * Δtl) * ϕythat
        ldiv_y!(ϕ, n.plan, ϕythat)
    else
        # FFT y
        x, y, ξx, ξy = grid_y(n.plan)
        mul_y!(ϕythat, n.plan, ϕ)
        @. ϕythat = exp(im * (coeffΔ * ξy^2 + Ω * x * ξy) * Δtl) * ϕythat
        ldiv_y!(ϕ, n.plan, ϕythat)
        # FFT x
        x, y, ξx, ξy = grid_x(n.plan)
        mul_x!(ϕxthat, n.plan, ϕ)
        @. ϕxthat = exp(im * (coeffΔ * ξx^2 - Ω * y * ξx) * Δtl) * ϕxthat
        ldiv_x!(ϕ, n.plan, ϕxthat)
    end
    return nothing
end

function solveLapRot!(n::AbstractNumModel{F,P},
                      Δtl; reverse::Bool=false) where {F<:AbstractField3D,P<:GrossPitaevskiiParameters}
    # field
    ϕ = n.f.ϕ
    # parameters
    coeffΔ, Ω = n.param.coeffΔ, n.param.Ω
    # temporary fields
    ϕxthat = n.plan.ϕx_hat
    ϕythat = n.plan.ϕy_hat
    ϕzthat = n.plan.ϕz_hat
    if !reverse
        # FFT x
        x, y, z, ξx, ξy, ξz = grid_x(n.plan)
        mul_x!(ϕxthat, n.plan, ϕ)
        @. ϕxthat = exp(im * (coeffΔ * ξx^2 - Ω * y * ξx) * Δtl) * ϕxthat
        ldiv_x!(ϕ, n.plan, ϕxthat)
        # FFT y
        x, y, z, ξx, ξy, ξz = grid_y(n.plan)
        mul_y!(ϕythat, n.plan, ϕ)
        @. ϕythat = exp(im * (coeffΔ * ξy^2 + Ω * x * ξy) * Δtl) * ϕythat
        ldiv_y!(ϕ, n.plan, ϕythat)
        # FFT z
        x, y, z, ξx, ξy, ξz = grid_z(n.plan)
        mul_z!(ϕzthat, n.plan, ϕ)
        @. ϕzthat = exp(im * (coeffΔ * ξz^2) * Δtl) * ϕzthat
        ldiv_z!(ϕ, n.plan, ϕzthat)
    else
        # FFT z
        x, y, z, ξx, ξy, ξz = grid_z(n.plan)
        mul_z!(ϕzthat, n.plan, ϕ)
        @. ϕzthat = exp(im * (coeffΔ * ξz^2) * Δtl) * ϕzthat
        ldiv_z!(ϕ, n.plan, ϕzthat)
        # FFT y
        x, y, z, ξx, ξy, ξz = grid_y(n.plan)
        mul_y!(ϕythat, n.plan, ϕ)
        @. ϕythat = exp(im * (coeffΔ * ξy^2 + Ω * x * ξy) * Δtl) * ϕythat
        ldiv_y!(ϕ, n.plan, ϕythat)
        # FFT x
        x, y, z, ξx, ξy, ξz = grid_x(n.plan)
        mul_x!(ϕxthat, n.plan, ϕ)
        @. ϕxthat = exp(im * (coeffΔ * ξx^2 - Ω * y * ξx) * Δtl) * ϕxthat
        ldiv_x!(ϕ, n.plan, ϕxthat)
    end
    return nothing
end

function solveNL!(n::AbstractNumModel{F,P},
                  Δtl) where {F<:AbstractField,P<:GrossPitaevskiiParameters}
    # ϕ ↦ exp ( -i ( V + ∥ϕ∥² ) Δt ) ϕ
    @.n.f.ϕ = exp(-1im * (n.param.pot.V + n.param.β * abs2(n.f.ϕ)) * Δtl) * n.f.ϕ
end
