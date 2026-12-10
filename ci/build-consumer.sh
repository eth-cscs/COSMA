#!/bin/bash
# Builds ci/consumer, a downstream CMake project, against the cosma installed
# by the build job (unpacked to /dev/shm/spack-stage), as a user would: with
# the compiler and cmake of the uenv view and find_package(cosma).

set -xeo pipefail

source /dev/shm/spack-stage/cosma-env.sh
export PATH=/user-environment/env/cosma/bin:$PATH

cmake -S ./ci/consumer -B /dev/shm/spack-stage/consumer \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_Fortran_COMPILER=gfortran \
  -Dcosma_ROOT="$(cat /dev/shm/spack-stage/cosma-prefix)"
cmake --build /dev/shm/spack-stage/consumer --verbose

tar -cf consumer.tar /dev/shm/spack-stage/consumer
