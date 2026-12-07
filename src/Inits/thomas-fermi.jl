"""
    InitThomasFermi{F} <: AbstractInit{F}

Structure describing a Thomas-Fermi initializator.

It contains the following informations:

- `f`: a reference to a field.
- `β`: interaction coefficient.
- `γx`, `γy`, `γz`: quadratic trapping potential coefficients.

"""
struct InitThomasFermi{F} <: AbstractInit{F}
    f::F
    β::Real
    γx::Real
    γy::Real
    γz::Real
end

"""
    InitThomasFermi(f :: F, β :: Real; γx :: Real = 1., γy :: Real = 1., γz :: Real = 1.) where {F<:AbstractField}

Returns an `InitThomasFermi` initializator object.

Parameters are:

- `f`: a reference field.
- `β`: interaction coefficient.
- `γx`, `γy`, `γz`: quadratic trapping potential coefficients.

"""
function InitThomasFermi(f::F, β::Real; γx::Real=1.0, γy::Real=1.0,
                         γz::Real=1.0) where {F<:AbstractField}
    return InitThomasFermi{F}(f, β, γx, γy, γz)
end

"""
    initField!(init::InitThomasFermi{F}) where {F<:AbstractField2D}


Initialize a field using a `InitThomasFermi` initializer for 2D grids.

```math
ϕ = \\left\\lbrace
\\begin{aligned}
0&\\text{ if } γ_x x^2 + γ_y y^2 > ρ_0\\\\
\\sqrt{ρ_0 - (γ_x x^2 + γ_y y^2)}&\\text{ else}
\\end{aligned}
\\right.
```

with ``ρ_0 = \\sqrt{4β \\sqrt{γ_x γ_y} / π}``

!!! info
    ``ϕ`` is normalized in order to have ``∥ϕ∥_2 = 1``.
"""
function initField!(init::InitThomasFermi{F}) where {F<:AbstractField2D}
    FT = real(eltype(init.f.ϕ))
    ρ0 = FT(√(4 * init.β * √(init.γx * init.γy) / π))
    γx, γy = FT(init.γx), FT(init.γy)
    @. init.f.ϕ = sqrt(max(zero(FT), ρ0 - (γx * init.f.x^2 + γy * init.f.y^2)))
    normalize!(init.f)
    return nothing
end

"""
    initField!(init::InitThomasFermi{F}) where {F<:AbstractField3D}


Initialize a field using a `InitThomasFermi` initializer for 3D grids.

```math
ϕ = \\left\\lbrace
\\begin{aligned}
0&\\text{ if } γ_x x^2 + γ_y y^2 + γ_z z^2 > ρ_0\\\\
\\sqrt{ρ_0 - (γ_x x^2 + γ_y y^2 + γ_z z^2)}&\\text{ else}
\\end{aligned}
\\right.
```

with ``ρ_0 = (30 β \\sqrt{γ_x γ_y γ_z} / (8π))^{2/5}``

!!! info
    ``ϕ`` is normalized in order to have ``∥ϕ∥₂ = 1``.
"""
function initField!(init::InitThomasFermi{F}) where {F<:AbstractField3D}
    FT = real(eltype(init.f.ϕ))
    ρ0 = FT((30 * init.β * √(init.γx * init.γy * init.γz) / (8 * π))^(2 / 5))
    γx, γy, γz = FT(init.γx), FT(init.γy), FT(init.γz)
    @. init.f.ϕ = sqrt(max(zero(FT), ρ0 - (γx * init.f.x^2 + γy * init.f.y^2 + γz * init.f.z^2)))
    normalize!(init.f)
    return nothing
end

function Base.show(io::IO, init::InitThomasFermi{F}) where {F<:AbstractField3D}
    return print(io, "InitThomasFermi\n",
                 "  ├──────  parameters: γx $(init.γx) γy $(init.γy) γz $(init.γz) β $(init.β)\n",
                 "  ├──────────────  ρ₀ = (30 β √(γx γy γz) / 8π)^(2/5)\n",
                 "  └──────────────  ϕ = √max(0, ρ₀ - (γx x² + γy y² + γz z²))")
end

function Base.show(io::IO, init::InitThomasFermi{F}) where {F<:AbstractField2D}
    return print(io, "InitThomasFermi\n",
                 "  ├──────  parameters: γx $(init.γx) γy $(init.γy) β $(init.β)\n",
                 "  ├──────────────  μ = √(β γx γy)\n",
                 "  └──────────────  ϕ = √( √μ - V )")
end
