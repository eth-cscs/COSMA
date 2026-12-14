cmake_minimum_required(VERSION 4.1 FATAL_ERROR)

project(cosma
  DESCRIPTION "Communication Optimal Matrix Multiplication"
  HOMEPAGE_URL "https://github.com/eth-cscs/COSMA"
  VERSION 2.9.0
  LANGUAGES CXX)

include(FetchContent)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")
include(cmake/build_type.cmake)
include(cmake/adjust_mpiexec_flags.cmake)
set(CMAKE_EXPORT_COMPILE_COMMANDS "YES") # always write compile_commands.json

# Options
#

set(COSMA_GPU_BACKENDS_LIST "CUDA" "ROCM")
set(COSMA_SCALAPACK_LIST "OFF" "MKL" "CRAY_LIBSCI" "NVPL" "CUSTOM")
set(COSMA_BLAS_LIST   "auto" "MKL" "OPENBLAS" "FLEXIBLAS" "ARMPL" "CRAY_LIBSCI" "NVPL" "CUSTOM" "BLIS" "ATLAS" "CUDA" "ROCM" "OFF")
option(COSMA_WITH_TESTS "Generate the test target." ON)
option(COSMA_WITH_APPS "Generate the miniapp targets." ON)
option(COSMA_WITH_BENCHMARKS "Generate the benchmark targets." ON)
option(COSMA_WITH_PROFILING "Enable profiling." OFF)
option(COSMA_WITH_NCCL "Use NCCL as communication backend." OFF)
option(COSMA_WITH_RCCL "Use RCCL as communication backend." OFF)
option(COSMA_WITH_GPU_AWARE_MPI "Use gpu-aware MPI for communication." OFF)
option(COSMA_USE_UNIFIED_MEMORY "Use unified memory when GPU acceleration is ON" OFF)
option(BUILD_SHARED_LIBS "Build shared libraries." OFF)
set(COSMA_SCALAPACK "OFF" CACHE STRING "scalapack implementation. Can be MKL, CRAY_LIBSCI, NVPL, CUSTOM or OFF.")
set(COSMA_BLAS "OFF" CACHE STRING "Blas library for computations on host or GPU")

set(COSMA_BLAS_VENDOR "OFF")
set(COSMA_GPU_BACKEND "OFF")

set_property(CACHE COSMA_SCALAPACK PROPERTY STRINGS ${COSMA_SCALAPACK_LIST})
set_property(CACHE COSMA_BLAS PROPERTY STRINGS ${COSMA_BLAS_LIST})

# we keep the old cosma behavior of indicating GPU support as a blas
# implementation. We have to sort out what we should find for the FindBLAS and
# GPU supports since they are treated as separate components

if(COSMA_BLAS STREQUAL "OFF" OR NOT COSMA_BLAS IN_LIST COSMA_BLAS_LIST)
    message(FATAL_ERROR "Invalid COSMA_BLAS '${COSMA_BLAS}'. A BLAS implementation is needed, choices are: auto, MKL, OPENBLAS, FLEXIBLAS, ARMPL, CRAY_LIBSCI, NVPL, CUSTOM, BLIS, ATLAS, CUDA or ROCM")
endif()

if (COSMA_BLAS MATCHES "CUDA|ROCM")
  set(COSMA_GPU_BACKEND ${COSMA_BLAS})
  set(COSMA_BLAS_VENDOR "OFF")
else()
  set(COSMA_GPU_BACKEND "OFF")
  set(COSMA_BLAS_VENDOR ${COSMA_BLAS})
endif()

if ((COSMA_WITH_NCCL OR COSMA_WITH_RCCL) AND NOT COSMA_GPU_BACKEND IN_LIST COSMA_GPU_BACKENDS_LIST)
  message(FATAL_ERROR "NCCL (RCCL) can only be used with the GPU backend set to CUDA (ROCM).")
endif()

if (COSMA_WITH_GPU_AWARE_MPI AND NOT COSMA_GPU_BACKEND IN_LIST COSMA_GPU_BACKENDS_LIST)
  message(FATAL_ERROR "GPU-aware MPI can only be used with the GPU backend set to CUDA or ROCM.")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()

# Dependencies
# MPI
set(MPI_DETERMINE_LIBRARY_VERSION TRUE)
find_package(MPI COMPONENTS CXX REQUIRED)
adjust_mpiexec_flags()

# check if scalapack backend is valid
message(STATUS "Selected SCALAPACK backend for COSMA: ${COSMA_SCALAPACK}")

if(NOT COSMA_SCALAPACK IN_LIST COSMA_SCALAPACK_LIST)
  message(FATAL_ERROR "Invalid value for COSMA_SCALAPACK!")
endif()

# Threading model and integer size of the host BLAS (also used to select the
# MKL and NVPL ScaLAPACK libraries).
set(COSMA_BLAS_THREADING "openmp" CACHE STRING "threading model of the BLAS library")
set_property(CACHE COSMA_BLAS_THREADING PROPERTY STRINGS
  "sequential" "thread" "gnu-thread" "intel-thread" "tbb-thread" "openmp")
set(COSMA_BLAS_INTERFACE "32bits" CACHE STRING
  "integer size of the BLAS interface: 32bits or 64bits")
set_property(CACHE COSMA_BLAS_INTERFACE PROPERTY STRINGS "32bits" "64bits")
if(NOT COSMA_BLAS_INTERFACE MATCHES "^(32|64)bits$")
  message(FATAL_ERROR "COSMA_BLAS_INTERFACE must be 32bits or 64bits")
endif()
# The ScaLAPACK of MKL and NVPL is always LP64 (pxgemm takes 32-bit integers)
# and brings the LP64 BLAS of the vendor along: together with the ILP64 BLAS,
# both define the same BLAS symbols in one process.
if (COSMA_BLAS_INTERFACE STREQUAL "64bits" AND COSMA_SCALAPACK MATCHES "^(MKL|NVPL)$")
  message(FATAL_ERROR "COSMA_BLAS_INTERFACE=64bits cannot be combined with "
    "COSMA_SCALAPACK=${COSMA_SCALAPACK}: its ScaLAPACK is LP64 and links the "
    "32-bit BLAS of the same vendor.")
endif()

# ScaLAPACK from MKL, LibSci or NVPL implies the BLAS of the same vendor.
if (COSMA_GPU_BACKEND STREQUAL "OFF" AND COSMA_SCALAPACK MATCHES "^(MKL|CRAY_LIBSCI|NVPL)$")
  set(COSMA_BLAS_VENDOR ${COSMA_SCALAPACK})
endif()

# Host BLAS, located with CMake's FindBLAS. COSMA_BLAS selects BLA_VENDOR,
# unless BLA_VENDOR is given explicitly. For auto, CUSTOM and CRAY_LIBSCI all
# vendors are searched, including a BLAS linked implicitly by the compiler
# (Cray compiler wrappers); set BLA_VENDOR or BLAS_LIBRARIES to choose one.
if (NOT COSMA_BLAS_VENDOR STREQUAL "OFF")
  enable_language(C) # FindBLAS checks the BLAS symbols with the C compiler

  if (NOT DEFINED BLA_VENDOR)
    if (COSMA_BLAS_VENDOR STREQUAL "MKL")
      if (COSMA_BLAS_INTERFACE STREQUAL "64bits")
        set(BLA_VENDOR "Intel10_64ilp")
      else()
        set(BLA_VENDOR "Intel10_64lp")
      endif()
      if (COSMA_BLAS_THREADING STREQUAL "sequential")
        string(APPEND BLA_VENDOR "_seq")
      endif()
    elseif (COSMA_BLAS_VENDOR STREQUAL "OPENBLAS")
      set(BLA_VENDOR "OpenBLAS")
    elseif (COSMA_BLAS_VENDOR STREQUAL "FLEXIBLAS")
      set(BLA_VENDOR "FlexiBLAS")
    elseif (COSMA_BLAS_VENDOR STREQUAL "BLIS")
      set(BLA_VENDOR "FLAME")
    elseif (COSMA_BLAS_VENDOR STREQUAL "ATLAS")
      set(BLA_VENDOR "ATLAS")
    elseif (COSMA_BLAS_VENDOR STREQUAL "NVPL")
      set(BLA_VENDOR "NVPL")
    elseif (COSMA_BLAS_VENDOR STREQUAL "ARMPL")
      set(BLA_VENDOR "Arm")
      if (COSMA_BLAS_INTERFACE STREQUAL "64bits")
        string(APPEND BLA_VENDOR "_ilp64")
      endif()
      if (NOT COSMA_BLAS_THREADING STREQUAL "sequential")
        string(APPEND BLA_VENDOR "_mp")
      endif()
    endif()
  endif()

  if (NOT DEFINED BLA_SIZEOF_INTEGER)
    if (COSMA_BLAS_INTERFACE STREQUAL "64bits")
      set(BLA_SIZEOF_INTEGER 8)
    else()
      set(BLA_SIZEOF_INTEGER 4)
    endif()
  endif()

  if (NOT DEFINED BLA_THREAD)
    if (COSMA_BLAS_THREADING STREQUAL "sequential")
      set(BLA_THREAD "SEQ")
    else()
      set(BLA_THREAD "OMP")
    endif()
  endif()

  # FindBLAS links threaded MKL against the OpenMP runtime of the compiler
  # (mkl_gnu_thread) only if OpenMP was found before.
  if (NOT COSMA_BLAS_THREADING STREQUAL "sequential")
    find_package(OpenMP)
  endif()

  find_package(BLAS REQUIRED)
  # cosma links its own target: BLAS::BLAS belongs to the consumers of
  # cosmaConfig.cmake, which define cosma::blas with the same libraries.
  add_library(cosma::blas INTERFACE IMPORTED)
  target_link_libraries(cosma::blas INTERFACE BLAS::BLAS)
  # BLAS libraries given by the user (-DBLAS_LIBRARIES, a cache entry) are
  # passed on to the consumers of cosmaConfig.cmake instead of a new search.
  if (DEFINED CACHE{BLAS_LIBRARIES})
    set(COSMA_BLAS_LIBRARIES "${BLAS_LIBRARIES}")
    set(COSMA_BLAS_LINKER_FLAGS "${BLAS_LINKER_FLAGS}")
  endif()
  message(STATUS "COSMA BLAS (BLA_VENDOR=${BLA_VENDOR}): ${BLAS_LIBRARIES}")
endif()

# ScaLAPACK of MKL and NVPL: the vendors' CMake packages, found here and in
# cosmaConfig.cmake; FindSCALAPACK only checks for their targets. Not searched
# for if the libraries are given explicitly (-DSCALAPACK_LIBRARIES).
if (NOT SCALAPACK_LIBRARIES AND COSMA_SCALAPACK STREQUAL "MKL")
  # oneMKL's MKLConfig.cmake (MKL_DIR, MKL_ROOT or env MKLROOT). Its options
  # are set as normal variables: with CMP0077 NEW, option() and the cache
  # defaults of MKLConfig keep them, and nothing is written to the user's cache.
  set(ENABLE_BLACS ON)
  set(ENABLE_SCALAPACK ON)
  # pxgemm takes 32-bit integers: always the LP64 ScaLAPACK, whatever
  # COSMA_BLAS_INTERFACE is (it applies to the BLAS only)
  if (DEFINED MKL_INTERFACE AND NOT MKL_INTERFACE STREQUAL "lp64")
    message(FATAL_ERROR "MKL_INTERFACE=${MKL_INTERFACE}: COSMA needs the lp64 "
      "interface of the MKL ScaLAPACK")
  endif()
  set(MKL_INTERFACE lp64)
  if (NOT DEFINED MKL_THREADING)
    if (COSMA_BLAS_THREADING STREQUAL "sequential")
      set(MKL_THREADING sequential)
    elseif (COSMA_BLAS_THREADING STREQUAL "tbb-thread")
      set(MKL_THREADING tbb_thread)
    elseif (COSMA_BLAS_THREADING STREQUAL "intel-thread"
            OR CMAKE_CXX_COMPILER_ID MATCHES "Intel")
      set(MKL_THREADING intel_thread)
    else()
      # openmp, thread, gnu-thread: same threading layer as FindBLAS picks
      set(MKL_THREADING gnu_thread)
    endif()
  endif()
  if (NOT DEFINED MKL_MPI)
    if (MPI_CXX_LIBRARY_VERSION_STRING MATCHES "Open MPI")
      set(MKL_MPI openmpi)
    elseif (MPI_CXX_LIBRARY_VERSION_STRING MATCHES "MPICH|MVAPICH|CRAY MPICH")
      set(MKL_MPI mpich)
    else()
      set(MKL_MPI intelmpi)
    endif()
  endif()
  # CONFIG: do not pick up a FindMKL.cmake from CMAKE_MODULE_PATH
  find_package(MKL CONFIG REQUIRED)
elseif (NOT SCALAPACK_LIBRARIES AND COSMA_SCALAPACK STREQUAL "NVPL")
  # BLAS comes from FindBLAS (BLA_VENDOR=NVPL)
  find_package(nvpl_lapack CONFIG REQUIRED)
  find_package(nvpl_scalapack CONFIG REQUIRED)
endif()

if (NOT COSMA_SCALAPACK MATCHES "OFF")
  find_package(SCALAPACK REQUIRED)
endif ()

set(COSTA_WITH_PROFILING ${COSMA_WITH_PROFILING} CACHE INTERNAL "")
set(COSTA_SCALAPACK ${COSMA_SCALAPACK} CACHE INTERNAL "")

FetchContent_Declare(
  costa
  GIT_REPOSITORY https://github.com/eth-cscs/costa.git
  GIT_TAG        2484769535772f807d402901ffca63bb6678dd42 # v2.3.0
  FIND_PACKAGE_ARGS NAMES costa
)

# the joy of fetch_content. if we build costa and cosma together
# fetch_content will pick up the FindSCALAPACK from cosma NOT costa.
if (NOT TARGET costa::scalapack::scalapack AND NOT COSMA_SCALAPACK MATCHES "OFF")
  # an alias cannot point to another alias
  get_target_property(_cosma_scalapack cosma::scalapack ALIASED_TARGET)
  if (NOT _cosma_scalapack)
    set(_cosma_scalapack cosma::scalapack)
  endif()
  add_library(costa::scalapack::scalapack ALIAS ${_cosma_scalapack})
  unset(_cosma_scalapack)
endif ()

FetchContent_MakeAvailable(costa)

# these are only GPU-backends
if (COSMA_GPU_BACKEND MATCHES "CUDA|ROCM")
  set(TILEDMM_GPU_BACKEND ${COSMA_GPU_BACKEND} CACHE INTERNAL "")
  FetchContent_Declare(
    Tiled-MM
    GIT_REPOSITORY https://github.com/eth-cscs/Tiled-MM.git
    GIT_TAG      0eb75179e670a04c649b50ae5e91bb71b43e4d06 # v2.3.2
    FIND_PACKAGE_ARGS NAMES tiled-MM
  )
  FetchContent_MakeAvailable(Tiled-MM)

  if (COSMA_WITH_NCCL)
    find_package(CUDAToolkit REQUIRED)
    find_package(NCCL REQUIRED)
  elseif (COSMA_WITH_RCCL)
    find_package(hip REQUIRED)
    find_package(rccl REQUIRED)
  endif()

  if (NOT TARGET Tiled-MM::Tiled-MM)
      message("Tiled-mm target not found")
  endif ()

endif()

if (COSMA_WITH_PROFILING)
  FetchContent_Declare(
    semiprof
    GIT_REPOSITORY  https://github.com/bcumming/semiprof.git
    GIT_TAG         f132142ff2215dfa073e416fa7911d8877d62752
    FIND_PACKAGE_ARGS NAMES semiprof
  )
  FetchContent_MakeAvailable(semiprof)
endif ()

if (COSMA_WITH_TESTS OR COSMA_WITH_APPS)
  FetchContent_Declare(
    cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
    GIT_TAG        4bf61f08697b110d9e3991864650a405b3dd515d # v3.2.1
    FIND_PACKAGE_ARGS NAMES cxxopts
  )
  FetchContent_MakeAvailable(cxxopts)
endif()

if (NOT TARGET Tiled-MM::Tiled-MM)
      message("Tiled-mm target not found")
endif ()
# preserve rpaths when installing and make the install folder relocatable
# use `CMAKE_SKIP_INSTALL_RPATH` to skip this
# https://spack.readthedocs.io/en/latest/workflows.html#write-the-cmake-build
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES
  "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}" isSystemDir)
# skip RPATH if COSMA is installed to system directories
if(isSystemDir STREQUAL "-1")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
  if(APPLE)
    set(basePoint @loader_path)
  else()
    set(basePoint $ORIGIN)
  endif()
  file(RELATIVE_PATH relDir ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}
    ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
  set(CMAKE_INSTALL_RPATH ${basePoint} ${basePoint}/${relDir})
endif()

# COSMA
#
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

add_subdirectory(src/cosma)

install(DIRECTORY "${cosma_SOURCE_DIR}/src/cosma"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING
  PATTERN "*.hpp"
  PATTERN "*.h")

write_basic_package_version_file(
  "${cosma_BINARY_DIR}/cosmaConfigVersion.cmake"
  VERSION ${cosma_VERSION}
  COMPATIBILITY SameMajorVersion)

configure_file("${cosma_SOURCE_DIR}/cmake/cosma.pc.in"
  "${cosma_BINARY_DIR}/cosma.pc"
  @ONLY)

configure_file("${cosma_SOURCE_DIR}/cmake/cosmaConfig.cmake.in"
  "${cosma_BINARY_DIR}/cosmaConfig.cmake"
  @ONLY)

write_basic_package_version_file(
  "${cosma_BINARY_DIR}/cosmaConfigVersion.cmake"
  VERSION "${cosma_VERSION}"
  COMPATIBILITY SameMajorVersion)

install(FILES "${cosma_BINARY_DIR}/cosmaConfig.cmake"
  "${cosma_BINARY_DIR}/cosmaConfigVersion.cmake"
  "${cosma_BINARY_DIR}/cosmaConfigVersion.cmake"
  "${cosma_SOURCE_DIR}/cmake/FindSCALAPACK.cmake"
  "${cosma_SOURCE_DIR}/cmake/FindCRAY_LIBSCI.cmake"
  "${cosma_SOURCE_DIR}/cmake/FindNCCL.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cosma")

install(FILES "${cosma_BINARY_DIR}/cosma.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

if(COSMA_WITH_TESTS)
  add_subdirectory(libs/gtest_mpi)
  enable_testing()
  add_subdirectory(tests)
endif()

if(COSMA_WITH_APPS)
  add_subdirectory(miniapp)
endif()

if(COSMA_WITH_BENCHMARKS AND NOT COSMA_BLAS MATCHES "OPENBLAS")
  add_subdirectory(benchmarks)
endif()

