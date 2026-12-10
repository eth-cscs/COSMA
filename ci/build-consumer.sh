#!/bin/bash
# Builds ci/consumer, a downstream CMake project, against the cosma installed
# by the build job (unpacked to /dev/shm/spack-stage), as a user would: with
# the cray-mpich wrappers mpic++ and mpif90, cmake of the uenv view, and
# find_package(cosma).

set -xeo pipefail

source /dev/shm/spack-stage/cosma-env.sh
export PATH=/user-environment/env/cosma/bin:$PATH

# The test jobs run without LD_LIBRARY_PATH, so the binaries must find every
# library through their RPATH. CMake leaves directories in LIBRARY_PATH (set
# to MKL's lib by spack load) out of the RPATH. The compiler's own runtime
# libraries need nothing: spack's gcc adds an RPATH to them itself.
unset LIBRARY_PATH

cmake -S ./ci/consumer -B /dev/shm/spack-stage/consumer \
  -DCMAKE_CXX_COMPILER=mpic++ \
  -DCMAKE_Fortran_COMPILER=mpif90 \
  -Dcosma_ROOT="$(cat /dev/shm/spack-stage/cosma-prefix)"
cmake --build /dev/shm/spack-stage/consumer --verbose

tar -cf consumer.tar /dev/shm/spack-stage/consumer
