#!/bin/bash

# !!! --------------------------------- !!!
# !!! Adjust the script to your system. !!!
# !!! --------------------------------- !!!

# Clean the build directory.
#
#rm -rf CMakeCache.txt CMakeFiles

# Requires CMake >= 4.1.

# If oneMKL is used, make its CMake package (MKLConfig.cmake) findable, e.g.
# by sourcing oneMKL's setvars.sh, or with -D MKL_DIR=<mkl>/lib/cmake/mkl
#
#source <FIXME:oneapi_dir>/setvars.sh

# If GPU back end is used (Tiled-MM), set the following path:
#
#export CUDA_PATH=<FIXME> 

# Options
# ^^^^^^^
# 
# `CMAKE_BUILD_TYPE` := Debug|Release|Profile (default: Release)
#
# `BUILD_SHARED_LIBS` := ON|OFF (default: OFF)
#    Must be ON for `cosma_pxgemm`, the library overriding the ScaLAPACK
#    `p?gemm` routines. `cosma_prefixed_pxgemm` (`cosma_p?gemm`) is always built
#    if ScaLAPACK is enabled.
#
# `COSMA_WITH_TESTS`: = ON|OFF (default: ON if COSMA is not a subproject)
#    Enables tests.
#
# `COSMA_WITH_APPS`: = ON|OFF (default: ON if COSMA is not a subproject)
#    Enables miniapps.
#
# `COSMA_WITH_BENCHMARKS`: = ON|OFF (default: ON if COSMA is not a subproject)
#    Enables benchmarks.
#
# `COSMA_WITH_PROFILING`: = ON|OFF (default: OFF)
#    Enables profiling of COSMA with `semiprof`.
#
# BLAS (required, select one of:)
#
# `COSMA_BLAS` := auto|MKL|OPENBLAS|FLEXIBLAS|ARMPL|CRAY_LIBSCI|NVPL|BLIS|ATLAS|CUSTOM|CUDA|ROCM
#
#    The host BLAS is located with CMake's FindBLAS. `COSMA_BLAS` selects its
#    `BLA_VENDOR`, which can also be given directly. For auto, CUSTOM and
#    CRAY_LIBSCI all vendors are searched. CUDA and ROCM select the GPU back end.
#
# `COSMA_BLAS_INTERFACE` := 32bits|64bits (default: 32bits)
#    Integer size of the BLAS interface. The ScaLAPACK interface is always
#    32 bits (LP64); 64bits cannot be combined with COSMA_SCALAPACK=MKL|NVPL.
#
# `COSMA_BLAS_THREADING` := openmp|sequential|thread|gnu-thread|intel-thread|tbb-thread (default: openmp)
#    Threading model of the BLAS (and of the MKL/NVPL ScaLAPACK).
#
# `BLAS_LIBRARIES` := <list of libraries>
#    Use these BLAS libraries instead of searching for them.
#
# ScaLAPACK (select one of:)
#
# `COSMA_SCALAPACK` := OFF|MKL|CRAY_LIBSCI|NVPL|CUSTOM (default: OFF)
#
#    MKL, CRAY_LIBSCI and NVPL imply the BLAS of the same vendor. MKL uses
#    oneMKL's MKLConfig.cmake; `MKL_THREADING` and `MKL_MPI` are passed on
#    to it. pxgemm takes 32-bit integers: the LP64 ScaLAPACK of MKL and NVPL
#    is always used, an ILP64 ScaLAPACK is not supported.
#
# `SCALAPACK_LIBRARIES` := <list of libraries>
#    Use these ScaLAPACK libraries instead of searching for them.
#
#    Note: Mixing OpenMP runtimes results in performance issues. If you use 
#          COSMA within a large application, make sure that a single OpenMP
#          back end is used. If using GCC, that should be GNU OpenMP, except
#          on Mac. COSMA automically selects the right OpenMP runtime back end 
#          based on platform and compiler.
#
cmake <FIXME:cosma_source_dir> \
  -D CMAKE_INSTALL_PREFIX=<FIXME:cosma_install_dir> \

