# AGENTS.md

Guidance for coding agents working on COSMA, a communication-optimal
distributed matrix multiplication library (C++14, MPI, optional CUDA/ROCm),
with a drop-in replacement for ScaLAPACK's `p?gemm`.

## Layout

- `src/`: the library. Public headers are in `src/includes/cosma/`
  (`#include <cosma/multiply.hpp>`). Private ones sit next to the sources
  (`#include "communicator.hpp"` in `src/`, `<communicator.hpp>` in tests,
  miniapps, utils and benchmarks). `multiply.cpp`, `strategy.cpp` and the
  communicators implement the algorithm. `local_multiply.cpp`
  does the local GEMM: `gemm_cpu.cpp` (host BLAS) or `gpu/gemm_gpu.cpp`
  (Tiled-MM).
- ScaLAPACK wrappers, all in `src/` (headers in `src/includes/cosma/`):
  - `pxgemm.cpp` / `pxgemm.h` → `cosma_pxgemm`: overrides `p?gemm` / `p?gemm_`.
    Built only with `BUILD_SHARED_LIBS=ON`.
  - `prefixed_pxgemm.cpp` / `prefixed_pxgemm.h` → `cosma_prefixed_pxgemm`:
    `cosma_p?gemm` / `cosma_p?gemm_`, leaving ScaLAPACK untouched.
  - `cosma_pxgemm.cpp` → `cosma_pxgemm_cpp`: templated `cosma::pxgemm`, used
    by the tests to compare against the real ScaLAPACK.
- `src/environment_variables.cpp` (`src/includes/cosma/environment_variables.hpp`): every runtime `COSMA_*`
  environment variable, with its default. Document new ones there and in the
  README table.
- `tests/`: GoogleTest tests (`test.*`), MPI ones use `libs/gtest_mpi`.
- `miniapp/`, `benchmarks/`, `utils/`: miniapps (`cosma_miniapp`,
  `pxgemm_miniapp`, ...), micro-benchmarks, shared test/miniapp helpers.
- `cmake/`: `cosmaConfig.cmake.in` (installed package config),
  `FindSCALAPACK.cmake`, `FindCRAY_LIBSCI.cmake`, `FindNCCL.cmake`.
- `spack_repo/cosma/packages/`: spack recipes for `cosma` and `tiled-mm`.
- `ci/`: CSCS CI (see below), `ci/consumer/` is a downstream test project.
- `scripts/build.sh`: annotated template of a CMake invocation.

## Building

CMake >= 4.1 is required. COSTA, Tiled-MM and cxxopts are pulled with
`FetchContent` (or found with `find_package` if installed); the
`libs/COSTA`, `libs/Tiled-MM` and `libs/cxxopts` submodules are not used by
the build. `libs/gtest_mpi` is in-tree.

```bash
cmake -S . -B build \
  -DCOSMA_BLAS=MKL -DCOSMA_SCALAPACK=MKL \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

- `COSMA_BLAS` is required: `auto|MKL|OPENBLAS|FLEXIBLAS|ARMPL|CRAY_LIBSCI|NVPL|BLIS|ATLAS|CUSTOM|CUDA|ROCM`.
  `CUDA`/`ROCM` select the GPU back end.
- Host BLAS is found with CMake's `FindBLAS`: `COSMA_BLAS` maps to
  `BLA_VENDOR`, which can also be given directly. `COSMA_BLAS_THREADING`
  selects the threading. The BLAS interface is always 32-bit (LP64); an
  ILP64 BLAS is not supported.
- `COSMA_SCALAPACK`: `OFF|MKL|CRAY_LIBSCI|NVPL|CUSTOM`. MKL uses oneMKL's
  `MKLConfig.cmake` (`MKL_THREADING`, `MKL_MPI` are passed on). pxgemm takes
  32-bit integers: the LP64 ScaLAPACK of MKL/NVPL is always used; an ILP64
  ScaLAPACK is not supported.
- `-DBLAS_LIBRARIES=...` / `-DSCALAPACK_LIBRARIES=...` skip the search; the
  installed `cosmaConfig.cmake` hands them on to consumers.

When adding or changing a dependency or option, update
`cmake/cosmaConfig.cmake.in` too, so that `find_package(cosma)` resolves the
same libraries for consumers, and the option list in `scripts/build.sh` and
the README.

## Testing

Tests are built with `COSMA_WITH_TESTS=ON` (the default for a top-level
build) and run with MPI:

```bash
ctest --test-dir build --output-on-failure
# or a single test, e.g.
mpirun -n 16 build/tests/test.pdgemm
```

`test.multiply` and `test.pdgemm` need 16 ranks, `test.scalar_matmul` 8,
`test.multiply_using_layout` and `test.finalize_hook` 4; use
`--oversubscribe` on a workstation. `test.pdgemm` is only built with
ScaLAPACK enabled.

Changes to the installed headers, exported targets or `cosmaConfig.cmake.in`
should be checked with `ci/consumer`, a downstream project built against an
installed COSMA:

```bash
cmake -S ci/consumer -B build-consumer -Dcosma_ROOT=<install prefix>
cmake --build build-consumer
mpirun -n 4 build-consumer/consumer.pxgemm   # also consumer.prefixed_pxgemm, consumer.pxgemm_fortran, consumer.multiply
```

The `pdgemm` consumers fail if the dynamic linker does not bind `pdgemm_` to
COSMA.

## CI (CSCS)

Triggered automatically (no manual trigger required):

- `ci/cscs.yml`, GH200 (CUDA) container build and tests.
- `ci/cscs-mc.yml`, eiger (zen2), uenv with MKL. Stages:
  base uenv (`ci/uenv-recipe-zen2/`, builds the latest release to pull in the
  dependencies) → COSMA from the checked-out sources via `spack develop`
  (`ci/build-cpu.sh`) → `ci/consumer` (`ci/build-consumer.sh`) → tests.

`origin` has a branch named `ci`, so branch names starting with `ci/` cannot
be pushed; use `ci-...`.

## Spack recipe

`spack_repo/cosma/packages/cosma/package.py` is kept in sync with the
upstream spack-packages recipe. Gate behaviour of unreleased changes on the
next release (`when="@2.9:"`), not on `@master`: `master` sorts above all
numbered versions, so it is covered as well.

## Releases

The version is `project(cosma VERSION ...)` in `CMakeLists.txt`. The
installed package uses `SameMajorVersion` compatibility. A release also needs
a `version(...)` entry with the tarball's sha256 in the spack recipe.

## Style

- C++14, formatted with the repository's `.clang-format` (LLVM based,
  4-space indent). Format only the lines you change.
- Public C headers (`*.h`) need `extern "C"` guards.
- Public headers live in `src/includes/cosma/` and are listed in a
  target's `FILE_SET HEADERS` in `src/CMakeLists.txt`; only those are
  installed: the include closure of
  `multiply.hpp`/`cinterface.hpp` for `cosma`, `cosma_pxgemm.hpp`,
  `pxgemm.h` and `prefixed_pxgemm.h`.
  Every other header is private: in-tree code can include it, but an
  installed header must not.
  The GPU build options are not macros: code that depends on them goes into a
  source file chosen by `src/CMakeLists.txt` (`src/gpu/`, or its CPU/MPI
  counterpart in `src/`), behind `src/device.hpp`, `src/collectives.hpp`,
  `local_gemm` or `pinned_buffers`. So every header is the same in every build.
  Dependencies that no installed header needs are linked PRIVATE.
- Commit subjects: short, imperative, no prefix required.
