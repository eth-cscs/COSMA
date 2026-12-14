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

if (COSMA_GPU_BACKEND MATCHES "OFF")
	LIST(APPEND cosma_src_files blas.cpp)
endif ()

if (COSMA_GPU_BACKEND MATCHES "ROCM" OR COSMA_GPU_BACKEND MATCHES "CUDA")
  list(APPEND cosma_src_files "pinned_buffers.cpp")
  if (COSMA_WITH_NCCL OR COSMA_WITH_RCCL)
    list(APPEND cosma_src_files "gpu/nccl_utils.cpp")
  endif()
  if (COSMA_WITH_GPU_AWARE_MPI)
    list(APPEND cosma_src_files "gpu/gpu_aware_mpi_utils.cpp")
  endif()
endif()

# build options that change the public headers, see config.hpp.in
if (COSMA_GPU_BACKEND MATCHES "CUDA|ROCM")
  set(COSMA_CONFIG_HAVE_GPU 1)
else()
  set(COSMA_CONFIG_HAVE_GPU 0)
endif()
if (COSMA_WITH_NCCL OR COSMA_WITH_RCCL)
  set(COSMA_CONFIG_WITH_NCCL 1)
else()
  set(COSMA_CONFIG_WITH_NCCL 0)
endif()
if (COSMA_WITH_GPU_AWARE_MPI)
  set(COSMA_CONFIG_WITH_GPU_AWARE_MPI 1)
else()
  set(COSMA_CONFIG_WITH_GPU_AWARE_MPI 0)
endif()
set(cosma_generated_include_dir "${cosma_BINARY_DIR}/include")
configure_file(config.hpp.in "${cosma_generated_include_dir}/cosma/config.hpp" @ONLY)

add_library(cosma ${cosma_src_files})

# The public headers, in includes/cosma: the ones a consumer of multiply.hpp
# and cinterface.hpp needs, installed with cosma. The headers next to the
# sources (src/) are private and only reachable from inside the build tree.
target_sources(cosma PUBLIC
  FILE_SET HEADERS
  BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/includes" "${cosma_generated_include_dir}"
  FILES
    includes/cosma/aligned_allocator.hpp
    includes/cosma/buffer.hpp
    includes/cosma/cinterface.hpp
    includes/cosma/context.hpp
    includes/cosma/environment_variables.hpp
    includes/cosma/interval.hpp
    includes/cosma/layout.hpp
    includes/cosma/mapper.hpp
    includes/cosma/math_utils.hpp
    includes/cosma/matrix.hpp
    includes/cosma/memory_pool.hpp
    includes/cosma/multiply.hpp
    includes/cosma/pinned_buffers.hpp
    includes/cosma/strategy.hpp
    "${cosma_generated_include_dir}/cosma/config.hpp")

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
    # included by context.hpp and memory_pool.hpp
    $<$<BOOL:${COSMA_CONFIG_HAVE_GPU}>:Tiled-MM::Tiled-MM>
  PRIVATE
    $<$<STREQUAL:${COSMA_GPU_BACKEND},OFF>:cosma::blas>
    $<TARGET_NAME_IF_EXISTS:cosma::nccl>
    $<TARGET_NAME_IF_EXISTS:roc::rccl>
    $<$<BOOL:${COSMA_WITH_PROFILING}>:semiprof::semiprof>)

target_compile_definitions(cosma
  PUBLIC
    $<$<STREQUAL:${COSMA_GPU_BACKEND},ROCM>:__HIP_PLATFORM_HCC__>
  PRIVATE
    # also set by cosma/config.hpp, for the sources that test them first
    $<$<BOOL:${COSMA_CONFIG_HAVE_GPU}>:COSMA_HAVE_GPU>
    $<$<BOOL:${COSMA_CONFIG_WITH_NCCL}>:COSMA_WITH_NCCL>
    $<$<BOOL:${COSMA_CONFIG_WITH_GPU_AWARE_MPI}>:COSMA_WITH_GPU_AWARE_MPI>
    $<$<STREQUAL:${COSMA_GPU_BACKEND},OFF>:COSMA_WITH_BLAS>
    $<$<AND:$<STREQUAL:${COSMA_GPU_BACKEND},OFF>,$<STREQUAL:${COSMA_BLAS_INTERFACE},64bits>>:COSMA_BLAS_INT64>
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
      PRIVATE cosma $<$<BOOL:${COSMA_WITH_PROFILING}>:semiprof::semiprof>)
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
