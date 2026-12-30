#!/usr/bin/env python3


import matplotlib
import matplotlib.pyplot as plt
import numpy as np


matplotlib.use('Agg')
procs = np.array([4, 9, 16])
time_2d = np.array([0.15, 0.09, 0.07])
time_1d = np.array([0.20, 0.15, 0.14])

speedup_2d = time_2d[0] / time_2d
speedup_1d = time_1d[0] / time_1d
eff_2d = speedup_2d / procs
eff_1d = speedup_1d / procs

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(procs, speedup_2d, 'o-', label='2D')
ax1.plot(procs, speedup_1d, 's--', label='1D')
ax1.set_xlabel('Число процессов')
ax1.set_ylabel('Ускорение')
ax1.legend()
ax1.grid(True)

ax2.plot(procs, eff_2d, 'o-', label='2D')
ax2.plot(procs, eff_1d, 's--', label='1D')
ax2.set_xlabel('Число процессов')
ax2.set_ylabel('Эффективность')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('speedup_efficiency.png', dpi=150)
print('Сохранено: speedup_efficiency.png')