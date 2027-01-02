set(INSTALLED_TARGETS_LIST "")
set(cosma_src_files
  buffer.cpp
  communicator.cpp
  context.cpp
  interval.cpp
  layout.cpp
  local_multiply.cpp
  mapper.cpp
  math_utils.cpp
  matrix.cpp
  memory_pool.cpp
  multiply.cpp
  one_sided_communicator.cpp
  strategy.cpp
  two_sided_communicator.cpp
  cinterface.cpp
  environment_variables.cpp)

set(COSMA_HAVE_GPU OFF)
if (COSMA_GPU_BACKEND MATCHES "CUDA|ROCM")
  set(COSMA_HAVE_GPU ON)
endif()
# RCCL has the API of NCCL and uses the same sources
set(COSMA_HAVE_NCCL OFF)
if (COSMA_WITH_NCCL OR COSMA_WITH_RCCL)
  set(COSMA_HAVE_NCCL ON)
endif()

# The private headers are the same in every build, see device.hpp. What depends
# on the build options is implemented in the source files chosen here.
if (COSMA_HAVE_GPU)
  list(APPEND cosma_src_files gpu/device_state.cpp pinned_buffers.cpp)
else()
  list(APPEND cosma_src_files blas.cpp device_state_cpu.cpp pinned_buffers_cpu.cpp)
endif()
if (COSMA_HAVE_NCCL)
  list(APPEND cosma_src_files gpu/nccl_utils.cpp)
else()
  list(APPEND cosma_src_files device_comm_none.cpp)
endif()
if (COSMA_WITH_GPU_AWARE_MPI)
  list(APPEND cosma_src_files gpu/gpu_aware_mpi_utils.cpp)
endif()

add_library(cosma ${cosma_src_files})

# The public headers, in includes/cosma: the ones a consumer of multiply.hpp
# and cinterface.hpp needs, installed with cosma. The headers next to the
# sources (src/) are private and only reachable from inside the build tree.
target_sources(cosma PUBLIC
  FILE_SET HEADERS
  BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/includes"
  FILES
    includes/cosma/buffer.hpp
    includes/cosma/cinterface.hpp
    includes/cosma/context.hpp
    includes/cosma/environment_variables.hpp
    includes/cosma/interval.hpp
    includes/cosma/layout.hpp
    includes/cosma/mapper.hpp
    includes/cosma/math_utils.hpp
    includes/cosma/matrix.hpp
    includes/cosma/multiply.hpp
    includes/cosma/strategy.hpp)

# in-tree code (tests, miniapps, benchmarks) may use the private headers too
target_include_directories(cosma PUBLIC
  $<BUILD_INTERFACE:${cosma_SOURCE_DIR}/src>
)

target_compile_features(cosma PUBLIC cxx_std_14)
# PUBLIC: what the installed headers need. The rest is PRIVATE, so that a
# consumer of a shared libcosma does not have to find it.
target_link_libraries(cosma
  PUBLIC
    MPI::MPI_CXX
    costa::costa
  PRIVATE
    $<$<BOOL:${COSMA_HAVE_GPU}>:Tiled-MM::Tiled-MM>
    $<$<STREQUAL:${COSMA_GPU_BACKEND},OFF>:cosma::blas>
    $<TARGET_NAME_IF_EXISTS:cosma::nccl>
    $<TARGET_NAME_IF_EXISTS:roc::rccl>
    $<$<BOOL:${COSMA_WITH_PROFILING}>:semiprof::semiprof>)

target_compile_definitions(cosma
  PRIVATE
    $<$<STREQUAL:${COSMA_GPU_BACKEND},ROCM>:__HIP_PLATFORM_HCC__>
    $<$<BOOL:${COSMA_HAVE_GPU}>:COSMA_HAVE_GPU>
    $<$<BOOL:${COSMA_HAVE_NCCL}>:COSMA_WITH_NCCL>
    $<$<BOOL:${COSMA_WITH_GPU_AWARE_MPI}>:COSMA_WITH_GPU_AWARE_MPI>
    $<$<STREQUAL:${COSMA_GPU_BACKEND},OFF>:COSMA_WITH_BLAS>
    $<$<BOOL:${COSMA_WITH_PROFILING}>:COSMA_WITH_PROFILING>)

list(APPEND INSTALLED_TARGETS_LIST "cosma")

if(COSMA_SCALAPACK)
  # templated cosma::pxgemm for matrices in the ScaLAPACK layout. It does not
  # define the ScaLAPACK p?gemm symbols, so that the tests can compare it to
  # the real ScaLAPACK. The two wrappers below are built on top of it.
  if(NOT TARGET cosma_pxgemm_cpp)
    add_library(cosma_pxgemm_cpp
      scalapack.cpp
      cosma_pxgemm.cpp)
    target_sources(cosma_pxgemm_cpp PUBLIC
      FILE_SET HEADERS
      BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/includes"
      FILES includes/cosma/cosma_pxgemm.hpp)
    target_link_libraries(cosma_pxgemm_cpp
      PUBLIC cosma::scalapack
      PRIVATE
        cosma
        $<$<BOOL:${COSMA_WITH_PROFILING}>:semiprof::semiprof>)
    target_compile_definitions(cosma_pxgemm_cpp
      PRIVATE $<$<BOOL:${COSMA_WITH_PROFILING}>:COSMA_WITH_PROFILING>)
    list(APPEND INSTALLED_TARGETS_LIST "cosma_pxgemm_cpp")
  endif()

  # overrides the ScaLAPACK p?gemm symbols; built as a shared library only,
  # because of the function interposing. ScaLAPACK is PUBLIC: the application
  # still uses ScaLAPACK (BLACS, descinit, ...), and cosma_pxgemm has to come
  # before it on the link line.
  if (NOT TARGET cosma_pxgemm AND BUILD_SHARED_LIBS)
    add_library(cosma_pxgemm pxgemm.cpp)
    target_sources(cosma_pxgemm PUBLIC
      FILE_SET HEADERS
      BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/includes"
      FILES includes/cosma/pxgemm.h)
    target_link_libraries(cosma_pxgemm
      PUBLIC cosma::scalapack
      PRIVATE cosma_pxgemm_cpp cosma)
    list(APPEND INSTALLED_TARGETS_LIST "cosma_pxgemm")
  endif()

  # the prefixed ScaLAPACK API (cosma_p?gemm), for users who don't want to
  # override the ScaLAPACK p?gemm with cosma
  add_library(cosma_prefixed_pxgemm prefixed_pxgemm.cpp)
  target_sources(cosma_prefixed_pxgemm PUBLIC
    FILE_SET HEADERS
    BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/includes"
    FILES includes/cosma/prefixed_pxgemm.h)
  target_link_libraries(cosma_prefixed_pxgemm
    PUBLIC cosma::scalapack
    PRIVATE cosma_pxgemm_cpp cosma)
  list(APPEND INSTALLED_TARGETS_LIST "cosma_prefixed_pxgemm")
endif()

install(TARGETS ${INSTALLED_TARGETS_LIST}
  EXPORT cosma_targets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

install(EXPORT cosma_targets
  FILE cosmaTargets.cmake
  NAMESPACE cosma::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cosma")
