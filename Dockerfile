FROM ubuntu:26.04

ARG JULIA_VERSION=1.12.7
ARG JULIA_FLOOR_VERSION=1.10.12

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends \
        git curl wget ca-certificates \
        git-lfs \
        libhdf5-openmpi-dev libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git lfs install --system

RUN wget -q https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-${JULIA_VERSION}-linux-x86_64.tar.gz \
    && tar -xzf julia-${JULIA_VERSION}-linux-x86_64.tar.gz -C /opt/ \
    && ln -s /opt/julia-${JULIA_VERSION}/bin/julia /usr/local/bin/julia \
    && rm julia-${JULIA_VERSION}-linux-x86_64.tar.gz

RUN wget -q https://julialang-s3.julialang.org/bin/linux/x64/1.10/julia-${JULIA_FLOOR_VERSION}-linux-x86_64.tar.gz \
    && tar -xzf julia-${JULIA_FLOOR_VERSION}-linux-x86_64.tar.gz -C /opt/ \
    && ln -s /opt/julia-${JULIA_FLOOR_VERSION} /opt/julia-1.10 \
    && rm julia-${JULIA_FLOOR_VERSION}-linux-x86_64.tar.gz

WORKDIR /builds/project
COPY Project.toml Manifest.toml ./
COPY src/ src/
ENV JULIA_MPI_BINARY=system \
    JULIA_HDF5_PATH=/usr/lib/x86_64-linux-gnu/hdf5/openmpi/
RUN julia -e 'using Pkg; Pkg.activate("."); Pkg.instantiate(); Pkg.build()'

RUN julia -e 'using Pkg; Pkg.activate("."); Pkg.precompile()'

RUN julia -e 'using Pkg; Pkg.activate("."); \
               Pkg.add("Documenter"); Pkg.add("Literate"); Pkg.add("WGLMakie"); \
               Pkg.add("JSServe"); Pkg.add("CairoMakie")'
