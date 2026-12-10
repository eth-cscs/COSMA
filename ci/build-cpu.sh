#!/bin/bash

set -xeuo pipefail

export SPACK_SYSTEM_CONFIG_PATH=/user-environment/config

# keep the stage directory and install cosma (and anything not in the uenv)
# into /dev/shm, so that it can be shipped to the test jobs as an artifact
spack config --scope=spack add config:build_stage:/dev/shm/spack-stage
spack config --scope=spack add config:install_tree:root:/dev/shm/spack-stage

spack env create -d ./spack-env
# make sure cray-mpich is used
spack -e ./spack-env add cray-mpich@9.2.1
spack -e ./spack-env add $SPEC

# build cosma from the checked out sources
spack -e ./spack-env develop -p $PWD cosma@master

cat ./spack-env/spack.yaml

spack -e ./spack-env concretize
spack -e ./spack-env install

# record the install prefix, used by the test jobs
spack -e ./spack-env location -i cosma > /dev/shm/spack-stage/cosma-prefix
spack -e ./spack-env find -lv cosma

# record the run environment of cosma and its dependencies, used by the
# consumer build job to find them
spack -e ./spack-env load --sh cosma > /dev/shm/spack-stage/cosma-env.sh

tar -cf builddir.tar /dev/shm/spack-stage
