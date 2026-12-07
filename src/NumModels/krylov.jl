function krylov!(n::AbstractNumModel, ϕ)
    normb = sqrt(mapreduce(x -> real(x * conj(x)), +, n.b))
    normb == 0 && return 0
    r = n.b - prodA(n, ϕ)
    rr = mapreduce(x -> real(x * conj(x)), +, r)
    if sqrt(rr) / normb < n.tolkrylov
        return 0
    end
    r₂ = copy(r)
    p = copy(r)
    rr₂ = mapreduce((x, y) -> real(x * conj(y)), +, r, r₂)
    niter = 0
    for i in 1:(n.nkrylov)
        niter = i
        Ap = prodA(n, p)
        Apr₂ = mapreduce((x, y) -> real(x * conj(y)), +, Ap, r₂)
        if Apr₂ == 0
            println_parallel("warning: Krylov solver breakdown (Apr2 == 0)")
            break
        end
        α = rr₂ / Apr₂
        s = r - α * Ap
        ss = mapreduce(x -> real(x * conj(x)), +, s)
        if sqrt(ss) / normb < n.tolkrylov
            @. ϕ = ϕ + α * p
            println_parallel("Number of Krylov iterations: $(i)")
            break
        end
        As = prodA(n, s)
        Ass = mapreduce((x, y) -> real(x * conj(y)), +, As, s)
        AsAs = mapreduce(x -> real(x * conj(x)), +, As)
        if AsAs == 0
            @. ϕ = ϕ + α * p
            println_parallel("warning: Krylov solver breakdown (AsAs == 0)")
            break
        end
        ω = Ass / AsAs
        @. ϕ = ϕ + α * p + ω * s
        rr₂old = rr₂
        r = s - ω * As
        rr = mapreduce(x -> real(x * conj(x)), +, r)
        if sqrt(rr) / normb < n.tolkrylov
            println_parallel("Number of Krylov iterations: $(i)")
            break
        elseif i == n.nkrylov
            println_parallel("warning: Krylov solver did not converge")
            break
        end
        rr₂ = mapreduce((x, y) -> real(x * conj(y)), +, r, r₂)
        if rr₂old == 0 || ω == 0
            println_parallel("warning: Krylov solver breakdown (rr2 == 0 or omega == 0)")
            break
        end
        β = rr₂ / rr₂old * α / ω
        p = r + β * (p - ω * Ap)
    end
    return niter
end

function krylovPreCond!(n::AbstractNumModel, ϕ)
    normb = sqrt(mapreduce((x, y) -> real(y * x * conj(y * x)), +, n.b, n.M))
    normb == 0 && return 0
    r = n.M .* (n.b .- prodA(n, ϕ))
    rr = mapreduce(x -> real(x * conj(x)), +, r)
    if sqrt(rr) / normb < n.tolkrylov
        return 0
    end
    r₂ = copy(r)
    p = copy(r)
    rr₂ = mapreduce((x, y) -> real(x * conj(y)), +, r, r₂)
    niter = 0
    for i in 1:(n.nkrylov)
        niter = i
        Ap = n.M .* prodA(n, p)
        Apr₂ = mapreduce((x, y) -> real(x * conj(y)), +, Ap, r₂)
        if Apr₂ == 0
            println_parallel("warning: Krylov solver breakdown (Apr2 == 0)")
            break
        end
        α = rr₂ / Apr₂
        s = r - α * Ap
        ss = mapreduce(x -> real(x * conj(x)), +, s)
        if sqrt(ss) / normb < n.tolkrylov
            @. ϕ = ϕ + α * p
            println_parallel("Number of Krylov iterations: $(i)")
            break
        end
        As = n.M .* prodA(n, s)
        Ass = mapreduce((x, y) -> real(x * conj(y)), +, As, s)
        AsAs = mapreduce(x -> real(x * conj(x)), +, As)
        if AsAs == 0
            @. ϕ = ϕ + α * p
            println_parallel("warning: Krylov solver breakdown (AsAs == 0)")
            break
        end
        ω = Ass / AsAs
        @. ϕ = ϕ + α * p + ω * s
        rr₂old = rr₂
        r = s - ω * As
        rr = mapreduce(x -> real(x * conj(x)), +, r)
        if sqrt(rr) / normb < n.tolkrylov
            println_parallel("Number of Krylov iterations: $(i)")
            break
        elseif i == n.nkrylov
            println_parallel("warning: Krylov solver did not converge")
            break
        end
        rr₂ = mapreduce((x, y) -> real(x * conj(y)), +, r, r₂)
        if rr₂old == 0 || ω == 0
            println_parallel("warning: Krylov solver breakdown (rr2 == 0 or omega == 0)")
            break
        end
        β = rr₂ / rr₂old * α / ω
        p = r + β * (p - ω * Ap)
    end
    return niter
end
