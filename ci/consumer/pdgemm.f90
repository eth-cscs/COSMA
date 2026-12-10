! Multiplies two block-cyclic distributed matrices with the ScaLAPACK pdgemm,
! overridden by cosma_pxgemm, from Fortran and checks the result against the
! analytically known product (same matrices as pdgemm.cpp).
module consumer_utils
    use, intrinsic :: iso_c_binding
    implicit none

    type, bind(C) :: dl_info
        type(c_ptr) :: dli_fname, dli_fbase, dli_sname, dli_saddr
    end type

    interface
        function dlsym(handle, symbol) bind(C, name="dlsym")
            import :: c_ptr, c_char
            type(c_ptr), value :: handle
            character(kind=c_char) :: symbol(*)
            type(c_ptr) :: dlsym
        end function
        function dladdr(addr, info) bind(C, name="dladdr")
            import :: c_ptr, c_int, dl_info
            type(c_ptr), value :: addr
            type(dl_info) :: info
            integer(c_int) :: dladdr
        end function
        function strlen(s) bind(C, name="strlen")
            import :: c_ptr, c_size_t
            type(c_ptr), value :: s
            integer(c_size_t) :: strlen
        end function
    end interface

contains

    ! file name of the shared object the dynamic linker binds `symbol` to
    function symbol_provider(symbol) result(fname)
        character(len=*), intent(in) :: symbol
        character(len=:), allocatable :: fname
        type(c_ptr) :: sym
        type(dl_info) :: info
        character(kind=c_char), pointer :: chars(:)
        integer :: n, i

        fname = "?"
        sym = dlsym(c_null_ptr, symbol // c_null_char) ! RTLD_DEFAULT
        if (.not. c_associated(sym)) return
        if (dladdr(sym, info) == 0) return
        if (.not. c_associated(info%dli_fname)) return
        n = int(strlen(info%dli_fname))
        call c_f_pointer(info%dli_fname, chars, [n])
        fname = repeat(" ", n)
        do i = 1, n
            fname(i:i) = chars(i)
        end do
    end function

    ! global index (0-based) of local index `loc` (0-based) in a block-cyclic distribution
    integer function global_index(loc, nb, iproc, nprocs)
        integer, intent(in) :: loc, nb, iproc, nprocs
        global_index = (loc / nb * nprocs + iproc) * nb + mod(loc, nb)
    end function

    double precision function a_entry(i, l)
        integer, intent(in) :: i, l
        a_entry = 1.0d0 + mod(i + 2 * l, 7)
    end function

    double precision function b_entry(l, j)
        integer, intent(in) :: l, j
        b_entry = 1.0d0 - mod(3 * l + j, 5)
    end function

    double precision function c_entry(i, j)
        integer, intent(in) :: i, j
        c_entry = 0.5d0 * mod(i + j, 3)
    end function

end module

program consumer_pdgemm
    use consumer_utils
    implicit none

    integer, parameter :: m = 1000, n = 900, k = 800, nb = 32
    double precision, parameter :: alpha = 1.5d0, beta = 0.5d0
    integer, external :: numroc

    integer :: rank, nranks, ctxt, nprow, npcol, myrow, mycol, p
    integer :: ma, ka, kb, nbl, mc, nc, li, lj, i, j, l, info
    integer :: desca(9), descb(9), descc(9), ira(1), ica(1)
    double precision, allocatable :: a(:, :), b(:, :), c(:, :)
    double precision :: ref, max_err
    character(len=:), allocatable :: provider

    call blacs_pinfo(rank, nranks)

    ! process grid as square as possible
    nprow = 1
    do p = 1, nranks
        if (p * p > nranks) exit
        if (mod(nranks, p) == 0) nprow = p
    end do
    npcol = nranks / nprow

    call blacs_get(0, 0, ctxt)
    call blacs_gridinit(ctxt, 'R', nprow, npcol)
    call blacs_gridinfo(ctxt, nprow, npcol, myrow, mycol)

    ! the symbol the dynamic linker binds the call to must come from COSMA
    provider = symbol_provider("pdgemm_")
    if (rank == 0) print '(a, a)', 'pdgemm_ is provided by ', provider
    if (index(provider, 'cosma') == 0) then
        if (rank == 0) print '(a)', 'FAILED: pdgemm_ does not come from COSMA'
        call blacs_abort(ctxt, 1)
    end if

    ! A is m x k, B is k x n, C is m x n; all with block size nb x nb
    ma = numroc(m, nb, myrow, 0, nprow)
    ka = numroc(k, nb, mycol, 0, npcol)
    kb = numroc(k, nb, myrow, 0, nprow)
    nbl = numroc(n, nb, mycol, 0, npcol)
    mc = numroc(m, nb, myrow, 0, nprow)
    nc = numroc(n, nb, mycol, 0, npcol)

    allocate(a(max(1, ma), max(1, ka)), b(max(1, kb), max(1, nbl)), c(max(1, mc), max(1, nc)))
    do lj = 0, ka - 1
        do li = 0, ma - 1
            a(li + 1, lj + 1) = a_entry(global_index(li, nb, myrow, nprow), &
                                        global_index(lj, nb, mycol, npcol))
        end do
    end do
    do lj = 0, nbl - 1
        do li = 0, kb - 1
            b(li + 1, lj + 1) = b_entry(global_index(li, nb, myrow, nprow), &
                                        global_index(lj, nb, mycol, npcol))
        end do
    end do
    do lj = 0, nc - 1
        do li = 0, mc - 1
            c(li + 1, lj + 1) = c_entry(global_index(li, nb, myrow, nprow), &
                                        global_index(lj, nb, mycol, npcol))
        end do
    end do

    call descinit(desca, m, k, nb, nb, 0, 0, ctxt, max(1, ma), info)
    if (info /= 0) call blacs_abort(ctxt, 1)
    call descinit(descb, k, n, nb, nb, 0, 0, ctxt, max(1, kb), info)
    if (info /= 0) call blacs_abort(ctxt, 1)
    call descinit(descc, m, n, nb, nb, 0, 0, ctxt, max(1, mc), info)
    if (info /= 0) call blacs_abort(ctxt, 1)

    call pdgemm('N', 'N', m, n, k, alpha, a, 1, 1, desca, b, 1, 1, descb, &
                beta, c, 1, 1, descc)

    max_err = 0.0d0
    do lj = 0, nc - 1
        j = global_index(lj, nb, mycol, npcol)
        do li = 0, mc - 1
            i = global_index(li, nb, myrow, nprow)
            ref = 0.0d0
            do l = 0, k - 1
                ref = ref + a_entry(i, l) * b_entry(l, j)
            end do
            ref = alpha * ref + beta * c_entry(i, j)
            max_err = max(max_err, abs(c(li + 1, lj + 1) - ref) / max(1.0d0, abs(ref)))
        end do
    end do
    call dgamx2d(ctxt, 'A', ' ', 1, 1, max_err, 1, ira, ica, -1, -1, -1)

    if (rank == 0) then
        if (max_err < 1.0d-12) then
            print '(a, i0, a, i0, a, es10.3)', 'PASSED: ', nprow, ' x ', npcol, &
                ' process grid, max relative error ', max_err
        else
            print '(a, i0, a, i0, a, es10.3)', 'FAILED: ', nprow, ' x ', npcol, &
                ' process grid, max relative error ', max_err
        end if
    end if

    call blacs_gridexit(ctxt)
    call blacs_exit(0)
    if (max_err >= 1.0d-12) stop 1
end program
