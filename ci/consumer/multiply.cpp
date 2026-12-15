// A downstream application using the native COSMA C++ interface: it builds
// a Strategy, distributes A, B and C in the COSMA layout with CosmaMatrix,
// calls cosma::multiply and checks C = alpha*A*B + beta*C.
#include <cosma/multiply.hpp>

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <utility>

namespace {

// small integers: every product and sum is exact in double
double a_value(int i, int l) { return (i + 2 * l) % 7 - 3; }
double b_value(int l, int j) { return (3 * l + j) % 5 - 2; }
double c_value(int i, int j) { return (i + 4 * j) % 3 - 1; }

template <typename Fill>
void fill(cosma::CosmaMatrix<double> &M, Fill f) {
    double *data = M.matrix_pointer();
    for (size_t idx = 0; idx < M.matrix_size(); ++idx) {
        auto coord = M.global_coordinates(static_cast<int>(idx));
        data[idx] = f(coord.first, coord.second);
    }
}

} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    const int m = 200;
    const int n = 150;
    const int k = 120;
    const double alpha = 2.0;
    const double beta = -1.0;

    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    long long n_errors = 0;
    long long n_checked = 0;
    {
        auto ctx = cosma::make_context<double>();
        cosma::Strategy strategy(m, n, k, P);
        if (rank == 0) {
            std::cout << "Strategy = " << strategy << std::endl;
        }

        cosma::CosmaMatrix<double> A(ctx, 'A', strategy, rank);
        cosma::CosmaMatrix<double> B(ctx, 'B', strategy, rank);
        cosma::CosmaMatrix<double> C(ctx, 'C', strategy, rank);

        fill(A, a_value);
        fill(B, b_value);
        fill(C, c_value);

        cosma::multiply(A, B, C, strategy, comm, alpha, beta);

        const double *c = C.matrix_pointer();
        n_checked = static_cast<long long>(C.matrix_size());
        for (size_t idx = 0; idx < C.matrix_size(); ++idx) {
            auto coord = C.global_coordinates(static_cast<int>(idx));
            int i = coord.first;
            int j = coord.second;
            double ab = 0;
            for (int l = 0; l < k; ++l) {
                ab += a_value(i, l) * b_value(l, j);
            }
            double expected = alpha * ab + beta * c_value(i, j);
            if (std::abs(c[idx] - expected) > 1e-10) {
                if (n_errors < 10) {
                    std::printf("rank %d: C(%d,%d) = %g, expected %g\n",
                                rank, i, j, c[idx], expected);
                }
                ++n_errors;
            }
        }
    }

    long long total_errors = 0;
    long long total_checked = 0;
    MPI_Allreduce(
        &n_errors, &total_errors, 1, MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Allreduce(
        &n_checked, &total_checked, 1, MPI_LONG_LONG, MPI_SUM, comm);
    // the local blocks of C must cover the whole matrix
    bool ok = total_errors == 0 && total_checked == (long long)m * n;
    if (rank == 0) {
        std::printf("cosma::multiply: %s (%lld of %lld entries checked, "
                    "%lld wrong)\n",
                    ok ? "PASSED" : "FAILED",
                    total_checked,
                    (long long)m * n,
                    total_errors);
    }

    MPI_Finalize();
    return ok ? 0 : 1;
}
