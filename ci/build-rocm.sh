#!/bin/bash

set -xeuo pipefail

# keep the stage directory and install cosma (and anything not in the uenv)
# into /dev/shm, so that it can be shipped to the test jobs as an artifact
spack config --scope=spack add config:build_stage:/dev/shm/spack-stage
spack config --scope=spack add config:install_tree:root:/dev/shm/spack-stage

# the environment includes the configuration of the uenv (compilers,
# packages and the uenv store as upstream), at a higher precedence than the
# configuration of the spack clone
spack env create -d ./spack-env
spack -e ./spack-env config add "include:[/user-environment/config]"
spack -e ./spack-env config add "packages:all:variants:[amdgpu_target=${ROCM_ARCH},amdgpu_target_sram_ecc=${ROCM_ARCH},+rocm]"
# use the checked out recipe of cosma, not the copy in the uenv
spack -e ./spack-env config add "repos:cosma:$PWD/spack_repo/cosma"
# make sure cray-mpich is used
spack -e ./spack-env add cray-mpich@9.2.1+rocm
spack -e ./spack-env add "$SPEC"

# build cosma from the checked out sources
spack -e ./spack-env develop -p $PWD cosma@master

cat ./spack-env/spack.yaml

spack -e ./spack-env concretize
spack -e ./spack-env install

# record the install prefix, used by the test jobs
spack -e ./spack-env location -i cosma > /dev/shm/spack-stage/cosma-prefix
spack -e ./spack-env find -lv cosma

tar -cf builddir.tar /dev/shm/spack-stage
