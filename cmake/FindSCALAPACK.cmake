include(FindPackageHandleStandardArgs)

if(SCALAPACK_LIBRARIES)
  # libraries given explicitly (-DSCALAPACK_LIBRARIES=...): no search
  set(COSMA_SCALAPACK_LINK_LIBRARIES "${SCALAPACK_LIBRARIES}")
elseif(COSMA_SCALAPACK STREQUAL "MKL")
  # oneMKL's MKLConfig.cmake (MKL_DIR, MKL_ROOT or env MKLROOT). Its options
  # are set as normal variables: with CMP0077 NEW, option() and the cache
  # defaults of MKLConfig keep them, and nothing is written to the user's cache.
  set(ENABLE_BLACS ON)
  set(ENABLE_SCALAPACK ON)
  if(NOT DEFINED MKL_INTERFACE)
    if(COSMA_BLAS_INTERFACE STREQUAL "64bits")
      set(MKL_INTERFACE ilp64)
    else()
      set(MKL_INTERFACE lp64)
    endif()
  endif()
  if(NOT DEFINED MKL_THREADING)
    if(COSMA_BLAS_THREADING STREQUAL "sequential")
      set(MKL_THREADING sequential)
    elseif(COSMA_BLAS_THREADING STREQUAL "tbb-thread")
      set(MKL_THREADING tbb_thread)
    elseif(COSMA_BLAS_THREADING STREQUAL "intel-thread"
           OR CMAKE_CXX_COMPILER_ID MATCHES "Intel")
      set(MKL_THREADING intel_thread)
    else()
      # openmp, thread, gnu-thread: same threading layer as FindBLAS picks
      set(MKL_THREADING gnu_thread)
    endif()
  endif()
  if(NOT DEFINED MKL_MPI)
    # MPI is searched for with MPI_DETERMINE_LIBRARY_VERSION before
    if(MPI_CXX_LIBRARY_VERSION_STRING MATCHES "Open MPI")
      set(MKL_MPI openmpi)
    elseif(MPI_CXX_LIBRARY_VERSION_STRING MATCHES "MPICH|MVAPICH|CRAY MPICH")
      set(MKL_MPI mpich)
    else()
      set(MKL_MPI intelmpi)
    endif()
  endif()
  cmake_policy(PUSH)
  cmake_policy(SET CMP0077 NEW) # consumers of cosmaConfig.cmake may be older
  # CONFIG: do not pick up a FindMKL.cmake from CMAKE_MODULE_PATH
  find_package(MKL CONFIG REQUIRED)
  cmake_policy(POP)
  if(TARGET MKL::MKL_SCALAPACK)
    set(COSMA_SCALAPACK_LINK_LIBRARIES MKL::MKL_SCALAPACK)
  endif()
elseif(COSMA_SCALAPACK STREQUAL "CRAY_LIBSCI")
  find_package(CRAY_LIBSCI REQUIRED)
  get_target_property(COSMA_SCALAPACK_LINK_LIBRARIES cosma::BLAS::CRAY_LIBSCI::scalapack_link
    INTERFACE_LINK_LIBRARIES)
elseif(COSMA_SCALAPACK STREQUAL "NVPL")
  # NVPL's own CMake packages (nvpl_lapack, nvpl_scalapack); BLAS comes from
  # FindBLAS (BLA_VENDOR=NVPL).
  find_package(nvpl_lapack CONFIG REQUIRED)
  find_package(nvpl_scalapack CONFIG REQUIRED)
  if(COSMA_BLAS_INTERFACE STREQUAL "64bits")
    set(_nvpl_int "_ilp64")
  else()
    set(_nvpl_int "_lp64")
  endif()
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
  set(COSMA_SCALAPACK_LINK_LIBRARIES
    nvpl::scalapack${_nvpl_int}
    nvpl::blacs${_nvpl_int}${_nvpl_mpi}
    nvpl::lapack${_nvpl_int}${_nvpl_thread})
  foreach(_tgt IN LISTS COSMA_SCALAPACK_LINK_LIBRARIES)
    if(NOT TARGET ${_tgt})
      message(FATAL_ERROR "NVPL does not provide ${_tgt}")
    endif()
  endforeach()
elseif(COSMA_SCALAPACK STREQUAL "CUSTOM")
  find_library(COSMA_SCALAPACK_LINK_LIBRARIES
    NAMES scalapack
    HINTS
    ${_COSMA_SCALAPACK_LIBRARY_DIRS}
    ENV SCALAPACKROOT
    ENV SCALAPACK_ROOT
    ENV ORNL_SCALAPACK_ROOT
    ENV SCALAPACK_PREFIX
    ENV SCALAPACK_DIR
    ENV SCALAPACKDIR
    /usr/bin
    PATH_SUFFIXES lib
    DOC "Path to the scalapack library.")
endif()

find_package_handle_standard_args(SCALAPACK REQUIRED_VARS COSMA_SCALAPACK_LINK_LIBRARIES)

set(COSMA_SCALAPACK_FOUND "YES")

if (NOT TARGET cosma::scalapack::scalapack)
  add_library(cosma::scalapack::scalapack INTERFACE IMPORTED)
  set_target_properties(
    cosma::scalapack::scalapack PROPERTIES INTERFACE_LINK_LIBRARIES
    "${COSMA_SCALAPACK_LINK_LIBRARIES}")
endif()

mark_as_advanced(COSMA_SCALAPACK_LINK_LIBRARIES COSMA_SCALAPACK_FOUND)
