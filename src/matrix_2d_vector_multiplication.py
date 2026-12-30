#!/usr/bin/env python3
import numpy as np
from mpi4py import MPI
import sys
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
        x_full = read_vector('xData.dat')
    else:
        A_full = None
        x_full = None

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
        x_parts = []
        for r in range(num_row):
            for c in range(num_col):
                c_start = int(displs_N[c])
                c_count = int(rcounts_N[c])
                x_parts.append(x_full[c_start:c_start + c_count].copy())
    else:
        x_parts = None
    x_part = comm.scatter(x_parts, root=0)

    b_part_temp = A_part.dot(x_part)

    b_part = np.zeros(M_part, dtype=np.float64)
    comm_row.Reduce(b_part_temp, b_part, op=MPI.SUM, root=0)

    if col == 0:
        all_b_parts = comm_col.gather(b_part, root=0)
        if row == 0:
            b_full = np.concatenate(all_b_parts)
        else:
            b_full = None
    else:
        b_full = None

    if rank == 0:
        print("Вектор b (результат A*x):")
        print(b_full)

    comm_row.Free()
    comm_col.Free()


if __name__ == '__main__':
    main()