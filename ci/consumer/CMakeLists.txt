# A downstream project using an installed COSMA through find_package(cosma),
# the way a ScaLAPACK application would: it calls pdgemm and checks the result.
cmake_minimum_required(VERSION 3.22)
project(cosma-consumer LANGUAGES CXX Fortran)

find_package(cosma REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

# links cosma_pxgemm, which overrides the ScaLAPACK pdgemm_ symbol
add_executable(consumer.pxgemm pdgemm.cpp)
target_link_libraries(consumer.pxgemm PRIVATE cosma::cosma_pxgemm MPI::MPI_CXX ${CMAKE_DL_LIBS})

# links cosma_prefixed_pxgemm and calls cosma_pdgemm, ScaLAPACK is not overridden
add_executable(consumer.prefixed_pxgemm pdgemm.cpp)
target_compile_definitions(consumer.prefixed_pxgemm PRIVATE CONSUMER_PREFIXED)
target_link_libraries(consumer.prefixed_pxgemm PRIVATE cosma::cosma_prefixed_pxgemm MPI::MPI_CXX ${CMAKE_DL_LIBS})

# a Fortran application calling the ScaLAPACK pdgemm, overridden by cosma_pxgemm
add_executable(consumer.pxgemm_fortran pdgemm.f90)
target_link_libraries(consumer.pxgemm_fortran PRIVATE cosma::cosma_pxgemm ${CMAKE_DL_LIBS})

# the native C++ interface: CosmaMatrix, Strategy and cosma::multiply
add_executable(consumer.multiply multiply.cpp)
target_link_libraries(consumer.multiply PRIVATE cosma::cosma MPI::MPI_CXX)
