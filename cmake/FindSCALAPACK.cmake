# Defines cosma::scalapack for the ScaLAPACK selected by COSMA_SCALAPACK.
#
# - SCALAPACK_LIBRARIES given (-DSCALAPACK_LIBRARIES=...): used as is, no
#   search.
# - MKL, NVPL: the vendor's CMake packages (MKLConfig.cmake, nvpl_scalapack)
#   must have been found before; only their targets are checked here.
# - CRAY_LIBSCI, CUSTOM: the library is searched for.

include(FindPackageHandleStandardArgs)

if(SCALAPACK_LIBRARIES)
  set(COSMA_SCALAPACK_LINK_LIBRARIES "${SCALAPACK_LIBRARIES}")
  if(NOT TARGET cosma::scalapack)
    add_library(cosma::scalapack INTERFACE IMPORTED)
    set_target_properties(cosma::scalapack PROPERTIES
      INTERFACE_LINK_LIBRARIES "${COSMA_SCALAPACK_LINK_LIBRARIES}")
  endif()
elseif(COSMA_SCALAPACK STREQUAL "MKL")
  if(TARGET MKL::MKL_SCALAPACK)
    set(COSMA_SCALAPACK_LINK_LIBRARIES MKL::MKL_SCALAPACK)
    if(NOT TARGET cosma::scalapack)
      add_library(cosma::scalapack ALIAS MKL::MKL_SCALAPACK)
    endif()
  else()
    message(SEND_ERROR "MKL::MKL_SCALAPACK not found: find oneMKL with "
      "ENABLE_SCALAPACK=ON and ENABLE_BLACS=ON before ScaLAPACK.")
  endif()
elseif(COSMA_SCALAPACK STREQUAL "NVPL")
  # pxgemm takes 32-bit integers: always the LP64 ScaLAPACK, whatever
  # COSMA_BLAS_INTERFACE is (it applies to the BLAS only)
  set(_nvpl_int "_lp64")
  if(COSMA_BLAS_THREADING STREQUAL "sequential")
    set(_nvpl_thread "_seq")
  else()
    set(_nvpl_thread "_omp")
  endif()
  # BLACS for the MPI library in use: MPI_VERSION is the MPI standard, the
  # Open MPI release is taken from the library version string.
  if(MPI_CXX_LIBRARY_VERSION_STRING MATCHES "Open MPI v([0-9]+)")
    set(_nvpl_mpi "_openmpi${CMAKE_MATCH_1}")
  else()
    set(_nvpl_mpi "_mpich")
  endif()
  set(_nvpl_targets
    nvpl::scalapack${_nvpl_int}
    nvpl::blacs${_nvpl_int}${_nvpl_mpi}
    nvpl::lapack${_nvpl_int}${_nvpl_thread})
  set(COSMA_SCALAPACK_LINK_LIBRARIES "${_nvpl_targets}")
  foreach(_tgt IN LISTS _nvpl_targets)
    if(NOT TARGET ${_tgt})
      message(SEND_ERROR "${_tgt} not found: find nvpl_lapack and "
        "nvpl_scalapack before ScaLAPACK.")
      unset(COSMA_SCALAPACK_LINK_LIBRARIES)
    endif()
  endforeach()
  if(COSMA_SCALAPACK_LINK_LIBRARIES AND NOT TARGET cosma::scalapack)
    add_library(cosma::scalapack INTERFACE IMPORTED)
    set_target_properties(cosma::scalapack PROPERTIES
      INTERFACE_LINK_LIBRARIES "${COSMA_SCALAPACK_LINK_LIBRARIES}")
  endif()
  unset(_nvpl_int)
  unset(_nvpl_thread)
  unset(_nvpl_mpi)
  unset(_nvpl_targets)
elseif(COSMA_SCALAPACK STREQUAL "CRAY_LIBSCI")
  find_package(CRAY_LIBSCI)
  if(CRAY_LIBSCI_FOUND)
    set(COSMA_SCALAPACK_LINK_LIBRARIES cosma::BLAS::CRAY_LIBSCI::scalapack_link)
    if(NOT TARGET cosma::scalapack)
      add_library(cosma::scalapack ALIAS cosma::BLAS::CRAY_LIBSCI::scalapack_link)
    endif()
  endif()
elseif(COSMA_SCALAPACK STREQUAL "CUSTOM")
  find_library(COSMA_SCALAPACK_LIBRARY
    NAMES scalapack
    HINTS
    ENV SCALAPACKROOT
    ENV SCALAPACK_ROOT
    ENV ORNL_SCALAPACK_ROOT
    ENV SCALAPACK_PREFIX
    ENV SCALAPACK_DIR
    ENV SCALAPACKDIR
    PATH_SUFFIXES lib lib64
    DOC "Path to the scalapack library.")
  mark_as_advanced(COSMA_SCALAPACK_LIBRARY)
  if(COSMA_SCALAPACK_LIBRARY)
    set(COSMA_SCALAPACK_LINK_LIBRARIES "${COSMA_SCALAPACK_LIBRARY}")
    if(NOT TARGET cosma::scalapack)
      add_library(cosma::scalapack UNKNOWN IMPORTED)
      set_target_properties(cosma::scalapack PROPERTIES
        IMPORTED_LOCATION "${COSMA_SCALAPACK_LIBRARY}")
    endif()
  endif()
endif()

find_package_handle_standard_args(SCALAPACK
  REQUIRED_VARS COSMA_SCALAPACK_LINK_LIBRARIES)
