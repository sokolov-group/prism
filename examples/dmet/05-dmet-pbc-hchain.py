#!/usr/bin/env python

'''
Periodic DMET on a hydrogen chain: a Gamma-point supercell and a k-point mesh of the
same lattice, checked against periodic RHF and FCI on the supercell
'''

import numpy as np
import pyscf.fci
from pyscf.pbc import gto, scf, tools
from prism.dmet import (DMET, LocalIntegrals, KLocalIntegrals, make_cell_fragments,
                        make_fragments)

# Unit cell: two H atoms of a uniform chain at 1.8 bohr, 8 bohr of vacuum across it
cell = gto.Cell()
cell.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, 0.0, 1.8)]]
cell.a = np.diag([8.0, 8.0, 3.6])
cell.unit = 'B'
cell.basis = 'sto-6g'
cell.verbose = 4
cell.build()
kmesh = [1, 1, 4]

# k-point RHF, then one-shot DMET with the reference cell as the impurity
kmf = scf.KRHF(cell, cell.make_kpts(kmesh)).density_fit()
kmf.kernel()
ints = KLocalIntegrals(kmf)
dmet = DMET(ints, make_cell_fragments(ints), True, method='FCI')
e_k = dmet.oneshot() / ints.nkpts
print("k-point RHF energy per cell:        %.10f" % kmf.e_tot)
print("k-point DMET(FCI) energy per cell:  %.10f" % e_k)

# The same lattice as a Gamma-point supercell, with one H2 fragment per cell
scell = tools.super_cell(cell, kmesh)
mf = scf.RHF(scell).density_fit()
mf.kernel()
ints = LocalIntegrals(mf)
frags = make_fragments(scell, ints, [[2 * i, 2 * i + 1] for i in range(len(kmf.kpts))])
e_g = DMET(ints, frags, False, method='FCI').oneshot() / len(kmf.kpts)
print("Gamma-point DMET(FCI) energy per cell: %.10f" % e_g)

# FCI on the supercell Hamiltonian; the Ewald exchange term is -m/2 per electron.
mo = mf.mo_coeff
h1 = mo.T @ mf.get_hcore() @ mo
eri = mf.with_df.ao2mo(mo, compact=True)
e_fci = pyscf.fci.direct_spin0.kernel(h1, eri, mo.shape[1], scell.nelectron)[0]
e_fci += mf.energy_nuc() - 0.5 * tools.madelung(scell, np.zeros((1, 3))) * scell.nelectron
print("Supercell FCI energy per cell:      %.10f" % (e_fci / len(kmf.kpts)))
