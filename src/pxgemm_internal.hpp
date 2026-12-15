// helpers of the ScaLAPACK wrappers, not installed
#pragma once
#include "scalapack.hpp"

#include <string>
#include <vector>

namespace cosma {

/*
  If the matrix is very large, then its reshuffling is expensive.
  For this reason, try to adapt the strategy to the scalapack layout
  to minimize the need for reshuffling, even if it makes a 
  suoptimal communication scheme in COSMA.
*/
void adapt_strategy_to_block_cyclic_grid(// these will contain the suggested strategy prefix
                                         std::vector<int>& divisors, 
                                         std::string& dimensions,
                                         std::string& step_type,
                                         // multiplication problem size
                                         int m, int n, int k, int P,
                                         // global matrix dimensions
                                         scalapack::global_matrix_size& mat_dim_a,
                                         scalapack::global_matrix_size& mat_dim_b,
                                         scalapack::global_matrix_size& mat_dim_c,
                                         // block sizes
                                         scalapack::block_size& b_dim_a,
                                         scalapack::block_size& b_dim_b,
                                         scalapack::block_size& b_dim_c,
                                         // (i, j) denoting the submatrix coordinates
                                         int ia, int ja,
                                         int ib, int jb,
                                         int ic, int jc,
                                         // transpose flags
                                         char transa, char transb,
                                         // processor grid
                                         int procrows, int proccols,
                                         char order
                                         );

// scales the submatrix of C by beta
// The submatrix is defined by (ic-1, jc-1) and (ic-1+m, jc-1+n)
template <typename T>
void scale_matrix(const int* descc, T* c,
                  const int ic, const int jc,
                  const int m, const int n,
                  const T beta);


// checks if the problem is too small for COSMA
bool is_problem_too_small(int m, int n, int k);

} // namespace cosma
