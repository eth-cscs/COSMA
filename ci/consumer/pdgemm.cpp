// Multiplies two block-cyclic distributed matrices with pdgemm and checks the
// result against the analytically known product.
#include <mpi.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef CONSUMER_PREFIXED
#include <cosma/prefixed_pxgemm.h>
#define PDGEMM cosma_pdgemm_
#define PDGEMM_NAME "cosma_pdgemm_"
#else
#include <cosma/pxgemm.h>
#define PDGEMM pdgemm_
#define PDGEMM_NAME "pdgemm_"
#endif

extern "C" {
void Cblacs_get(int ictxt, int what, int* val);
void Cblacs_gridinit(int* ictxt, const char* order, int nprow, int npcol);
void Cblacs_gridinfo(int ictxt, int* nprow, int* npcol, int* myrow, int* mycol);
void Cblacs_gridexit(int ictxt);
int numroc_(const int* n, const int* nb, const int* iproc, const int* isrcproc,
            const int* nprocs);
void descinit_(int* desc, const int* m, const int* n, const int* mb, const int* nb,
               const int* irsrc, const int* icsrc, const int* ictxt, const int* lld,
               int* info);
}

namespace {
double a_entry(int i, int l) { return 1.0 + (i + 2 * l) % 7; }
double b_entry(int l, int j) { return 1.0 - (3 * l + j) % 5; }
double c_entry(int i, int j) { return 0.5 * ((i + j) % 3); }

// global index of local index `loc` in a block-cyclic distribution
int global_index(int loc, int nb, int iproc, int nprocs) {
    return (loc / nb * nprocs + iproc) * nb + loc % nb;
}
} // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    // the symbol the dynamic linker binds the call to must come from COSMA
    void* sym = dlsym(RTLD_DEFAULT, PDGEMM_NAME);
    Dl_info info{};
    const char* provider = (sym && dladdr(sym, &info) && info.dli_fname) ? info.dli_fname : "?";
    if (rank == 0)
        std::printf(PDGEMM_NAME " is provided by %s\n", provider);
    if (!std::strstr(provider, "cosma")) {
        if (rank == 0)
            std::fprintf(stderr, "FAILED: " PDGEMM_NAME " does not come from COSMA\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // process grid as square as possible
    int nprow = 1;
    for (int p = 1; p * p <= nranks; ++p)
        if (nranks % p == 0) nprow = p;
    int npcol = nranks / nprow;

    int ctxt;
    Cblacs_get(0, 0, &ctxt);
    Cblacs_gridinit(&ctxt, "R", nprow, npcol);
    int myrow, mycol;
    Cblacs_gridinfo(ctxt, &nprow, &npcol, &myrow, &mycol);

    const int m = 1000, n = 900, k = 800, nb = 32, zero = 0, one = 1;
    const double alpha = 1.5, beta = 0.5;

    // A is m x k, B is k x n, C is m x n; all with block size nb x nb
    auto local_rows = [&](int rows) { return numroc_(&rows, &nb, &myrow, &zero, &nprow); };
    auto local_cols = [&](int cols) { return numroc_(&cols, &nb, &mycol, &zero, &npcol); };
    const int ma = local_rows(m), ka = local_cols(k);
    const int kb = local_rows(k), nbl = local_cols(n);
    const int mc = local_rows(m), nc = local_cols(n);

    std::vector<double> a(std::max(1, ma * ka)), b(std::max(1, kb * nbl)), c(std::max(1, mc * nc));
    for (int lj = 0; lj < ka; ++lj)
        for (int li = 0; li < ma; ++li)
            a[li + lj * ma] = a_entry(global_index(li, nb, myrow, nprow),
                                      global_index(lj, nb, mycol, npcol));
    for (int lj = 0; lj < nbl; ++lj)
        for (int li = 0; li < kb; ++li)
            b[li + lj * kb] = b_entry(global_index(li, nb, myrow, nprow),
                                      global_index(lj, nb, mycol, npcol));
    for (int lj = 0; lj < nc; ++lj)
        for (int li = 0; li < mc; ++li)
            c[li + lj * mc] = c_entry(global_index(li, nb, myrow, nprow),
                                      global_index(lj, nb, mycol, npcol));

    int desca[9], descb[9], descc[9], info_a, info_b, info_c;
    const int lda = std::max(1, ma), ldb = std::max(1, kb), ldc = std::max(1, mc);
    descinit_(desca, &m, &k, &nb, &nb, &zero, &zero, &ctxt, &lda, &info_a);
    descinit_(descb, &k, &n, &nb, &nb, &zero, &zero, &ctxt, &ldb, &info_b);
    descinit_(descc, &m, &n, &nb, &nb, &zero, &zero, &ctxt, &ldc, &info_c);
    if (info_a || info_b || info_c) {
        std::fprintf(stderr, "descinit failed on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    PDGEMM("N", "N", &m, &n, &k, &alpha, a.data(), &one, &one, desca, b.data(), &one, &one,
           descb, &beta, c.data(), &one, &one, descc);

    double max_err = 0.0;
    for (int lj = 0; lj < nc; ++lj) {
        const int j = global_index(lj, nb, mycol, npcol);
        for (int li = 0; li < mc; ++li) {
            const int i = global_index(li, nb, myrow, nprow);
            double ref = 0.0;
            for (int l = 0; l < k; ++l)
                ref += a_entry(i, l) * b_entry(l, j);
            ref = alpha * ref + beta * c_entry(i, j);
            max_err = std::max(max_err, std::abs(c[li + lj * mc] - ref) / std::max(1.0, std::abs(ref)));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    const bool ok = max_err < 1e-12;
    if (rank == 0)
        std::printf("%s: %d x %d process grid, max relative error %g\n", ok ? "PASSED" : "FAILED",
                    nprow, npcol, max_err);

    Cblacs_gridexit(ctxt);
    MPI_Finalize();
    return ok ? 0 : 1;
}
