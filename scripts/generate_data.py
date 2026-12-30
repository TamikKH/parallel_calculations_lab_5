#!/usr/bin/env python3
"""Генерация тестовых данных для ЛР5."""
import numpy as np
import sys


def generate(M, N, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, N))
    x = rng.standard_normal(N)
    b = A.dot(x)
    return A, x, b


def save_all(M, N, prefix=''):
    A, x, b = generate(M, N)
    with open(f'{prefix}in.dat', 'w') as f:
        f.write(f'{M} {N}\n')
    with open(f'{prefix}AData.dat', 'w') as f:
        f.write(f'{M} {N}\n')
        np.savetxt(f, A, fmt='%.10f')
    with open(f'{prefix}xData.dat', 'w') as f:
        f.write(f'{N}\n')
        np.savetxt(f, x, fmt='%.10f')
    with open(f'{prefix}bRef.dat', 'w') as f:
        f.write(f'{M}\n')
        np.savetxt(f, b, fmt='%.10f')
    print(f'Сгенерированы данные: M={M}, N={N}')


if __name__ == '__main__':
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    save_all(M, N)