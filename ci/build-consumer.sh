#!/bin/bash
# Builds ci/consumer, a downstream CMake project, against the cosma installed
# by the build job (unpacked to /dev/shm/spack-stage), as a user would: in the
# cosma view of the uenv (its default view: the dependencies of cosma, without
# cosma), with the cray-mpich wrappers mpic++ and mpif90 and find_package(cosma).

set -xeo pipefail

cmake -S ./ci/consumer -B /dev/shm/spack-stage/consumer \
  -DCMAKE_CXX_COMPILER=mpic++ \
  -DCMAKE_Fortran_COMPILER=mpif90 \
  -Dcosma_ROOT="$(cat /dev/shm/spack-stage/cosma-prefix)"
cmake --build /dev/shm/spack-stage/consumer --verbose

tar -cf consumer.tar /dev/shm/spack-stage/consumer
