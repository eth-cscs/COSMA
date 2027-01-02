# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)


from spack_repo.builtin.build_systems.cmake import CMakePackage

from spack.package import *


class Cosma(CMakePackage):
    """
    Distributed Communication-Optimal Matrix-Matrix Multiplication Library
    """

    maintainers("haampie", "kabicm", "simonpintarelli", "mtaillefumier")
    homepage = "https://github.com/eth-cscs/COSMA"
    url = "https://github.com/eth-cscs/COSMA/archive/refs/tags/v2.6.6.tar.gz"
    git = "https://github.com/eth-cscs/COSMA.git"

    license("BSD-3-Clause")

    # note: The default archives produced with github do not have the archives
    #       of the submodules.
    version("master", branch="master", submodules=False)
    version("2.8.5", sha256="0ad8e42807cd52ca0e92d27304e2a178e449c88cbaf0d94a410e2487369a3fe1")
    version("2.8.4", sha256="b478cc239a99baf6fdf889d123308a6b01a4521330bdb3f4def457feb0f7dfa0")
    version("2.8.2", sha256="bcf42558c1cdc35e91f662a9e87ae606f22d0c1aaf0cb763a6e4385c412c8f6b")
    version("2.8.1", sha256="563bb0785dca32ede780a05ad424db9b6d7f473a909ca423931b96204e2b5d9c")
    version("2.8.0", sha256="fd5a0b64c2858858eac46d1a897d51d844cf68f303b480f2e2b3f5a04eb83b5c")
    version("2.7.1", sha256="ef9acaecf0c073cb3358ea6fed07388811ba2f47469ba3803eefff956403f50e")
    version("2.7.0", sha256="f4775d18379539d7bb5053bff8acb4e13d6ed31a9677f498d9099a7500488789")
    version("2.6.6", sha256="1604be101e77192fbcc5551236bc87888d336e402f5409bbdd9dea900401cc37")
    version("2.6.5", sha256="10d9b7ecc1ce44ec5b9e0c0bf89278a63029912ec3ea99661be8576b553ececf")
    version("2.6.4", sha256="6d7bd5e3005874af9542a329c93e7ccd29ca1a5573dae27618fac2704fa2b6ab")
    version("2.6.3", sha256="c2a3735ea8f860930bea6706d968497d72a1be0498c689b5bc4a951ffc2d1146")
    version("2.6.2", sha256="2debb5123cc35aeebc5fd2f8a46cfd6356d1e27618c9bb57129ecd09aa400940")
    version("2.6.1", sha256="69aa6634a030674f0d9be61e7b0bf0dc17acf0fc9e7a90b40e3179e2254c8d67")
    version("2.5.1", sha256="085b7787597374244bbb1eb89bc69bf58c35f6c85be805e881e1c0b25166c3ce")
    version("2.5.0", sha256="7f68bb0ee5c80f9b8df858afcbd017ad4ed87ac09439d13d7d890844dbdd3d54")
    version("2.4.0", sha256="5714315ce06d48037f86cfee2d7f19340643fee95e9d7f1e92dc1b623b67e395")
    version("2.3.0", sha256="0c01c2deb5a0cd177952178350188a62c42ce55e604d7948ac472f55bf0d4815")
    version("2.2.0", sha256="1eb92a98110df595070a12193b9221eecf9d103ced8836c960f6c79a2bd553ca")
    version("2.0.7", sha256="8d70bfcbda6239b6a8fbeaca138790bbe58c0c3aa576879480d2632d4936cf7e")
    version("2.0.2", sha256="4f3354828bc718f3eef2f0098c3bdca3499297497a220da32db1acd57920c68d")

    # We just need the libraries of cuda and rocm, so no need to extend
    # CudaPackage or ROCmPackage.
    variant("cuda", default=False, description="Build with cuBLAS support")
    variant("rocm", default=False, description="Build with rocBLAS support")
    variant("scalapack", default=False, description="Build with ScaLAPACK API")
    variant("shared", default=True, description="Build the shared library version")
    variant("tests", default=False, description="Build tests")
    variant("apps", default=False, description="Build miniapp")
    variant("profiling", default=False, description="Enable profiling")
    variant("gpu_direct", default=False, description="GPU aware MPI")
    variant(
        "unified_memory",
        default=False,
        description="Enable unified memory support",
        when="@2.8.2:+rocm",
    )

    with when("+cuda"):
        variant("nccl", default=False, description="Use cuda nccl")

    with when("+rocm"):
        variant("rccl", default=False, description="Use rocm rccl")

    conflicts("+gpu_direct", when="+nccl", msg="GPU-aware MPI and NCCL are mutually exclusive")
    conflicts("+gpu_direct", when="+rccl", msg="GPU-aware MPI and RCCL are mutually exclusive")

    depends_on("cxx", type="build")
    depends_on("c", type="build")
    depends_on("fortran", type="build")

    depends_on("cmake@3.22:", type="build")
    depends_on("cmake@4.1:", type="build", when="@2.9:")
    depends_on("mpi@3:")
    depends_on("blas", when="~cuda ~rocm")
    depends_on("scalapack", when="+scalapack")
    depends_on("cuda", when="+cuda")
    depends_on("rocblas", when="+rocm")
    depends_on("nccl", when="+nccl")
    depends_on("rccl", when="+rccl")

    with when("@2.6.3:"):
        depends_on("tiled-mm@2.2:+cuda", when="+cuda")
        depends_on("tiled-mm@2.2:+rocm", when="+rocm")

    with when("@2.6.1:2.6.2"):
        depends_on("tiled-mm@2.0+rocm", when="+rocm")
        depends_on("tiled-mm@2.0+cuda", when="+cuda")

    with when("@2.6.1:"):
        depends_on("costa")
        depends_on("costa+scalapack", when="+scalapack")
        depends_on("cxxopts", when="+apps")
        depends_on("cxxopts", when="+tests")
        depends_on("semiprof", when="+profiling")
        depends_on("costa+profiling", when="+profiling")

    depends_on("costa@2.3:", when="@2.8:")

    # COSMA calls the unsuffixed Fortran BLAS symbols (dgemm_)
    requires(
        "^[virtuals=blas] openblas symbol_suffix=none",
        when="^[virtuals=blas] openblas",
        msg="COSMA needs OpenBLAS without symbol suffix",
    )

    # COSMA uses the 32-bit (LP64) BLAS interface, and pxgemm takes 32-bit integers
    # (a variant on an anonymous virtual, "^[virtuals=blas] +ilp64", is not
    # supported by the concretizer, so list the providers with an ilp64 variant)
    for _blas in (
        "acfl",
        "amdblis",
        "aocl-blas",
        "armpl-gcc",
        "blis",
        "essl",
        "intel-oneapi-mkl",
        "nvpl-blas",
        "openblas",
    ):
        conflicts(
            f"^[virtuals=blas] {_blas}+ilp64",
            when="@2.9: ~cuda ~rocm",
            msg="COSMA needs a BLAS with 32-bit integers (LP64)",
        )

    # adds COSMA_BLAS=SSL2; applies to 2.6.3-2.6.6 only. Later versions take SSL2
    # as COSMA_BLAS=CUSTOM with BLAS_LIBRARIES from the spec (FindBLAS).
    patch("fj-ssl2.patch", when="@2.6.3:2.6.6 ^fujitsu-ssl2")

    def setup_build_environment(self, env: EnvironmentModifications) -> None:
        if self.spec.satisfies("+cuda"):
            env.set("CUDA_PATH", self.spec["cuda"].prefix)

    def cosma_blas_cmake_arg(self):
        # COSMA >= 2.9 locates the host BLAS with CMake's FindBLAS and gets the
        # libraries of the spec (see cmake_args): no vendor mapping needed.
        if self.spec.satisfies("@2.9:"):
            if self.spec.satisfies("+cuda"):
                return "CUDA"
            if self.spec.satisfies("+rocm"):
                return "ROCM"
            return "CUSTOM"

        query_to_cmake_arg = [
            ("+cuda", "CUDA"),
            ("+rocm", "ROCM"),
            ("^[virtuals=blas] intel-oneapi-mkl", "MKL"),
            ("^[virtuals=blas] cray-libsci", "CRAY_LIBSCI"),
            ("^[virtuals=blas] netlib-lapack", "CUSTOM"),
            ("^[virtuals=blas] openblas", "OPENBLAS"),
        ]

        if self.spec.satisfies("@2.6.3:2.6.6"):
            query_to_cmake_arg.append(("^[virtuals=blas] fujitsu-ssl2", "SSL2"))

        if self.version >= Version("2.4.0"):
            query_to_cmake_arg.extend(
                [
                    ("^[virtuals=blas] blis", "BLIS"),
                    ("^[virtuals=blas] amdblis", "BLIS"),
                    ("^[virtuals=blas] aocl-blas", "BLIS"),
                    ("^[virtuals=blas] atlas", "ATLAS"),
                ]
            )

        for query, cmake_arg in query_to_cmake_arg:
            if query in self.spec:
                return cmake_arg

        return "CUSTOM"

    def cosma_scalapack_cmake_arg(self):
        spec = self.spec

        if spec.satisfies("~scalapack"):
            return "OFF"
        # COSMA >= 2.9 takes the ScaLAPACK libraries of the spec (see cmake_args)
        elif spec.satisfies("@2.9:") and spec["scalapack"].libs.libraries:
            return "CUSTOM"
        elif spec.satisfies("^[virtuals=scalapack] intel-oneapi-mkl"):
            return "MKL"
        elif spec.satisfies("^cray-libsci"):
            return "CRAY_LIBSCI"

        return "CUSTOM"

    def cmake_args(self):
        args = [
            self.define_from_variant("COSMA_WITH_TESTS", "tests"),
            self.define_from_variant("COSMA_WITH_APPS", "apps"),
            self.define_from_variant("COSMA_WITH_NCCL", "nccl"),
            self.define_from_variant("COSMA_WITH_RCCL", "rccl"),
            self.define_from_variant("COSMA_WITH_GPU_AWARE_MPI", "gpu_direct"),
            self.define_from_variant("COSMA_WITH_PROFILING", "profiling"),
            self.define_from_variant("COSMA_USE_UNIFIED_MEMORY", "unified_memory"),
            self.define("COSMA_WITH_BENCHMARKS", False),
            self.define("COSMA_BLAS", self.cosma_blas_cmake_arg()),
            self.define("COSMA_SCALAPACK", self.cosma_scalapack_cmake_arg()),
            self.define_from_variant("BUILD_SHARED_LIBS", "shared"),
        ]

        if self.spec.satisfies("@2.9: ~cuda ~rocm"):
            blas = self.spec["blas"]
            # Pass the libraries of the spec to FindBLAS. An empty list (e.g. a
            # BLAS linked implicitly by Cray compiler wrappers) lets it search.
            if blas.libs.libraries:
                args.append(self.define("BLAS_LIBRARIES", blas.libs.libraries))

        if self.spec.satisfies("@2.9: +scalapack"):
            # Pass the libraries of the spec; COSMA then skips its own search.
            # For MKL they include BLACS for the MPI in use and the threading
            # layer of the MKL spec.
            scalapack_libs = self.spec["scalapack"].libs.libraries
            if scalapack_libs:
                args.append(self.define("SCALAPACK_LIBRARIES", scalapack_libs))

        return args
