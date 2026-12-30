#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI
import sys
import time
import os


def auxiliary_arrays_determination(length, num_parts):
    base = length // num_parts
    rem = length % num_parts
    rcounts = np.array([base + (1 if i < rem else 0)
                        for i in range(num_parts)], dtype=np.int32)
    displs = np.zeros(num_parts, dtype=np.int32)
    for i in range(1, num_parts):
        displs[i] = displs[i - 1] + rcounts[i - 1]
    return rcounts, displs


def resolve_path(filename):
    for c in (filename, os.path.join('data', filename),
              os.path.join('src', filename), os.path.join('..', filename)):
        if os.path.isfile(c):
            return c
    return filename


def read_matrix(filename):
    path = resolve_path(filename)
    with open(path, 'r') as f:
        lines = f.readlines()
    header = lines[0].split()
    M, N = int(header[0]), int(header[1])
    data = np.loadtxt(lines[1:], dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(M, N)
    return data


def read_vector(filename):
    path = resolve_path(filename)
    with open(path, 'r') as f:
        lines = f.readlines()
    header = lines[0].split()
    n = int(header[0])
    data = np.loadtxt(lines[1:], dtype=np.float64).flatten()
    return data[:n]


class CGContext:
    def __init__(self, comm, A_part, M_part, N_part,
                 comm_row, comm_col, row, col, rank):
        self.comm = comm
        self.A_part = A_part
        self.M_part = M_part
        self.N_part = N_part
        self.comm_row = comm_row
        self.comm_col = comm_col
        self.row = row
        self.col = col
        self.rank = rank


def matvec(ctx, x_part):
    b_temp = ctx.A_part.dot(x_part)
    b_part = np.zeros(ctx.M_part, dtype=np.float64)
    ctx.comm_row.Reduce(b_temp, b_part, op=MPI.SUM, root=0)
    if ctx.col == 0:
        return b_part
    return None


def matvec_transpose(ctx, y_part):
    y_part_all = ctx.comm_row.bcast(y_part if ctx.col == 0 else None, root=0)
    y_part_all = np.asarray(y_part_all, dtype=np.float64)
    z_temp = ctx.A_part.T.dot(y_part_all)
    z_part = np.zeros(ctx.N_part, dtype=np.float64)
    ctx.comm_col.Reduce(z_temp, z_part, op=MPI.SUM, root=0)
    if ctx.row == 0:
        return z_part
    return None


def conjugate_gradient_method(ctx, b_part, tol=1e-8, max_iter=1000, alpha=0.0):
    bN_part = matvec_transpose(ctx, b_part)
    x_part = np.zeros(ctx.N_part, dtype=np.float64)

    def get_x_all(x_row0):
        return ctx.comm_col.bcast(x_row0 if ctx.row == 0 else None, root=0)

    x_all = get_x_all(x_part)
    Ax = matvec(ctx, x_all)
    AtAx = matvec_transpose(ctx, Ax)

    if ctx.row == 0:
        r_part = bN_part - AtAx
        if alpha > 0.0:
            r_part = r_part - alpha * x_part
        p_part = r_part.copy()
        rsold = np.dot(r_part, r_part)
        rsold = ctx.comm_row.allreduce(rsold, op=MPI.SUM)
    else:
        r_part = None
        p_part = None
        rsold = 0.0
    rsold = ctx.comm.bcast(rsold, root=0)

    for it in range(max_iter):
        if rsold < tol * tol:
            break

        p_all = get_x_all(p_part)
        Ap = matvec(ctx, p_all)
        AtAp = matvec_transpose(ctx, Ap)

        if ctx.row == 0:
            pAtAp = np.dot(p_part, AtAp)
            if alpha > 0.0:
                pAtAp += alpha * np.dot(p_part, p_part)
            pAtAp = ctx.comm_row.allreduce(pAtAp, op=MPI.SUM)
        else:
            pAtAp = 0.0
        pAtAp = ctx.comm.bcast(pAtAp, root=0)

        alpha_cg = rsold / pAtAp

        if ctx.row == 0:
            x_part = x_part + alpha_cg * p_part
            r_part = r_part - alpha_cg * AtAp
            if alpha > 0.0:
                r_part = r_part - alpha_cg * alpha * p_part
            rsnew = np.dot(r_part, r_part)
            rsnew = ctx.comm_row.allreduce(rsnew, op=MPI.SUM)
        else:
            rsnew = 0.0
        rsnew = ctx.comm.bcast(rsnew, root=0)

        beta = rsnew / rsold
        if ctx.row == 0:
            p_part = r_part + beta * p_part

        rsold = rsnew

        if ctx.rank == 0 and (it % 50 == 0 or it == max_iter - 1):
            print(f"Итерация {it}: ||r||^2 = {rsold:.6e}", flush=True)

    return x_part if ctx.row == 0 else None


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    sqrt_np = int(np.sqrt(numprocs))
    if sqrt_np * sqrt_np != numprocs:
        if rank == 0:
            print(f"Ошибка: {numprocs} не полный квадрат", file=sys.stderr)
        comm.Abort(1)

    num_row = num_col = sqrt_np
    row = rank // num_col
    col = rank % num_col

    comm_col = comm.Split(color=col, key=rank)
    comm_row = comm.Split(color=row, key=rank)

    if rank == 0:
        with open(resolve_path('in.dat')) as f:
            M, N = map(int, f.read().split())
    else:
        M, N = None, None
    M, N = comm.bcast((M, N), root=0)

    rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)

    M_part = int(rcounts_M[row])
    N_part = int(rcounts_N[col])

    if rank == 0:
        A_full = read_matrix('AData.dat')
        if os.path.isfile(resolve_path('bData.dat')):
            b_full = read_vector('bData.dat')
        else:
            b_full = read_vector('bRef.dat')
    else:
        A_full = None
        b_full = None

    if rank == 0:
        strips = []
        for r in range(num_row):
            r_start = int(displs_M[r])
            r_count = int(rcounts_M[r])
            strip_r = A_full[r_start:r_start + r_count, :].copy()
            for c in range(num_col):
                strips.append(strip_r)
    else:
        strips = None
    strip = comm.scatter(strips, root=0)

    col_start = int(displs_N[col])
    col_count = int(rcounts_N[col])
    A_part = np.ascontiguousarray(strip[:, col_start:col_start + col_count])

    if rank == 0:
        b_parts = []
        for r in range(num_row):
            r_start = int(displs_M[r])
            r_count = int(rcounts_M[r])
            part = b_full[r_start:r_start + r_count].copy()
            for c in range(num_col):
                b_parts.append(part)
    else:
        b_parts = None
    b_part = comm.scatter(b_parts, root=0)

    ctx = CGContext(comm, A_part, M_part, N_part,
                    comm_row, comm_col, row, col, rank)

    t0 = time.time()
    x_part = conjugate_gradient_method(ctx, b_part, tol=1e-8, max_iter=1000, alpha=0.0)
    t1 = time.time()

    if rank == 0:
        print(f"Время МСГ: {t1 - t0:.6f} с", flush=True)

    if row == 0:
        all_x_parts = comm_row.gather(x_part, root=0)
        if col == 0:
            x_parallel = np.concatenate(all_x_parts)
            print("Решение x (первые 10):", x_parallel[:10], flush=True)
            x_numpy = np.linalg.lstsq(A_full, b_full, rcond=None)[0]
            err = np.linalg.norm(x_parallel - x_numpy) / np.linalg.norm(x_numpy)
            print(f"Относительная ошибка vs lstsq: {err:.6e}", flush=True)

    comm_row.Free()
    comm_col.Free()


if __name__ == '__main__':
    main()