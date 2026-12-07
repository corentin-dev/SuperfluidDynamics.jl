include("domain_topology.jl")

export print_parallel, println_parallel

"Global variable for print"
global _rank = -1

"""
$(SIGNATURES)

Only prints for rank 0.
"""
function print_parallel(arg...)
    r = _rank >= 0 ? _rank : (MPI.Initialized() ? MPI.Comm_rank(MPI.COMM_WORLD) : 0)
    if r == 0
        print(arg...)
    end
end

"""
$(SIGNATURES)

Only prints for rank 0.
"""
function println_parallel(arg...)
    r = _rank >= 0 ? _rank : (MPI.Initialized() ? MPI.Comm_rank(MPI.COMM_WORLD) : 0)
    if r == 0
        println(arg...)
    end
end
