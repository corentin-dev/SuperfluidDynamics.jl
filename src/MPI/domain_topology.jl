"""
$(TYPEDEF)

Abstract domain decomposition.
"""
abstract type AbstractDomainDecomposition{N} end

"""

Abstract MPI decomposition.
"""
abstract type AbstractMPIDecomposition{N} <: AbstractDomainDecomposition{N} end

"""
$(TYPEDEF)

MPI topology.

Describes the topology of multiple MPI processes.

$(TYPEDFIELDS)

Standard constructor is:

$(METHODLIST)
"""
struct MPITopo{N} <: AbstractMPIDecomposition{N}
    "communicator"
    comm::MPI.Comm
    "rank of current process"
    rank::Int
    "number of processes in communicator"
    size::Int
    "topology of communicator"
    topo::MPITopology

    """
    $(SIGNATURES)

    Final constructor for [`MPITopo`](@ref).
    """
    function MPITopo(N::Integer, comm::MPI.Comm, rank::Integer, size::Integer,
                     topo::MPITopology)
        global _rank = rank
        return new{N}(comm, Int(rank), Int(size), topo)
    end
end

"""
$(SIGNATURES)

Constructs a 1D MPI topology.
"""
function MPITopo1D()
    MPI.Initialized() || MPI.Init()
    mpi_comm = MPI.COMM_WORLD
    mpi_rank = MPI.Comm_rank(mpi_comm)
    mpi_size = MPI.Comm_size(mpi_comm)
    topo_dims = [0]
    MPI.Dims_create!(mpi_size, topo_dims)
    topo = MPITopology(mpi_comm, Tuple(topo_dims))
    global _rank
    _rank = mpi_rank
    return MPITopo(1, mpi_comm, mpi_rank, mpi_size, topo)
end

"""
$(SIGNATURES)

Constructs a 2D MPI topology.
"""
function MPITopo2D()
    MPI.Initialized() || MPI.Init()
    mpi_comm = MPI.COMM_WORLD
    mpi_rank = MPI.Comm_rank(mpi_comm)
    mpi_size = MPI.Comm_size(mpi_comm)
    topo_dims = [0, 0]
    MPI.Dims_create!(mpi_size, topo_dims)
    topo = MPITopology(mpi_comm, Tuple(topo_dims))
    global _rank
    _rank = mpi_rank
    return MPITopo(2, mpi_comm, mpi_rank, mpi_size, topo)
end

"""
$(SIGNATURES)

Constructs a 3D MPI topology.
"""
function MPITopo3D()
    MPI.Initialized() || MPI.Init()
    mpi_comm = MPI.COMM_WORLD
    mpi_rank = MPI.Comm_rank(mpi_comm)
    mpi_size = MPI.Comm_size(mpi_comm)
    topo_dims = [0, 0, 0]
    MPI.Dims_create!(mpi_size, topo_dims)
    topo = MPITopology(mpi_comm, Tuple(topo_dims))
    global _rank
    _rank = mpi_rank
    return MPITopo(3, mpi_comm, mpi_rank, mpi_size, topo)
end
