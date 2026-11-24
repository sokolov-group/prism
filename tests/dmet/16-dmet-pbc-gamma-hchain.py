# Copyright 2026 Prism Developers. All Rights Reserved.
#
# Licensed under the GNU General Public License v3.0;
# you may not use this file except in compliance with the License.
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.
#
# See the License file for the specific language governing
# permissions and limitations.
#
# Available at https://github.com/sokolov-group/prism
#
# Authors: Bryce Pickett <pickettosu@gmail.com>

import unittest
import numpy as np
import pyscf.fci
from pyscf.pbc import gto, scf, tools
from prism.dmet import DMET, LocalIntegrals, make_fragments

np.set_printoptions(linewidth=150, edgeitems=10, suppress=True)

# H8 chain at 1.8 bohr spacing in a Gamma-point cell
natom, bond = 8, 1.8
cell = gto.Cell()
cell.atom = [['H', (0.0, 0.0, bond * i)] for i in range(natom)]
cell.a = np.diag([6.0, 6.0, bond * natom])
cell.unit = 'B'
cell.basis = 'sto-6g'
cell.verbose = 0
cell.build()

# Coarse plane-wave grid for the plane-wave-fit check
cell_fft = cell.copy()
cell_fft.mesh = [15, 15, 41]
cell_fft.build()


def run_rhf(exxdiv, density_fit=True):
    if density_fit:
        mf = scf.RHF(cell, exxdiv=exxdiv).density_fit()
    else:
        mf = scf.RHF(cell_fft, exxdiv=exxdiv)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    return mf


def fci_energy(mf):
    # FCI on the Gamma-point Hamiltonian with the bare density-fitted integrals
    mo = mf.mo_coeff
    h1 = mo.T @ mf.get_hcore() @ mo
    eri = mf.with_df.ao2mo(mo, compact=True)
    e = pyscf.fci.direct_spin0.kernel(h1, eri, mo.shape[1], cell.nelectron,
                                      conv_tol=1e-12)[0]
    return e + mf.energy_nuc()


mf_none = run_rhf(None)
mf_ewald = run_rhf('ewald')
mf_fft = run_rhf(None, density_fit=False)
madelung = tools.madelung(cell, np.zeros((1, 3)))
e_fci = fci_energy(mf_none)
print("RHF energy, exxdiv=None:  %.10f" % mf_none.e_tot)
print("RHF energy, exxdiv=ewald: %.10f" % mf_ewald.e_tot)
print("FCI energy, exxdiv=None:  %.10f" % e_fci)

pairs = [[2 * i, 2 * i + 1] for i in range(natom // 2)]


def dmet_energy(mf, groups, method='FCI', localization='meta_lowdin', **kwargs):
    ints = LocalIntegrals(mf, list(range(mf.mol.nao_nr())), localization)
    frags = make_fragments(mf.mol, ints, groups)
    dmet = DMET(ints, frags, False, method=method, sc_method='NONE', **kwargs)
    return dmet.oneshot()


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        # The Ewald exchange term changes the energy by -m/2 per electron only.
        self.assertAlmostEqual(mf_ewald.e_tot - mf_none.e_tot,
                               -0.5 * madelung * cell.nelectron, 8)
        self.assertAlmostEqual(abs(mf_ewald.make_rdm1() - mf_none.make_rdm1()).max(), 0, 6)

    def test_rhf_identity(self):
        # RHF on every fragment reproduces the periodic mean field exactly.
        for mf in (mf_none, mf_ewald, mf_fft):
            e = dmet_energy(mf, pairs, fragment_methods={i: 'RHF' for i in range(4)})
            self.assertAlmostEqual(e, mf.e_tot, 8)

    def test_rhf_incomplete_tiling(self):
        # Orbitals outside the fragments enter through the mean-field Fock matrix.
        e = dmet_energy(mf_ewald, [[0, 1, 2, 3]], fragment_methods={0: 'RHF'})
        self.assertAlmostEqual(e, mf_ewald.e_tot, 8)

    def test_iao_identity(self):
        e = dmet_energy(mf_ewald, pairs, localization='iao',
                        fragment_methods={i: 'RHF' for i in range(4)})
        self.assertAlmostEqual(e, mf_ewald.e_tot, 8)

    def test_fci_whole_cell(self):
        # One fragment spanning the cell makes the embedding exact.
        whole = [list(range(natom))]
        self.assertAlmostEqual(dmet_energy(mf_none, whole), e_fci, 8)
        self.assertAlmostEqual(dmet_energy(mf_ewald, whole),
                               e_fci - 0.5 * madelung * cell.nelectron, 8)

    def test_casscf_cderi_whole_cell(self):
        # Full-space CASSCF through the three-index integrals equals FCI.
        e = dmet_energy(mf_none, [list(range(natom))], method='CASSCF',
                        ncas=natom, nelecas=natom)
        self.assertAlmostEqual(e, e_fci, 7)

    def test_fci_pairs(self):
        e = dmet_energy(mf_ewald, pairs)
        print("One-shot DMET-FCI, H2 fragments: %.10f" % e)
        self.assertAlmostEqual(e, -4.388598384133, 6)


if __name__ == "__main__":
    print("Gamma-point periodic DMET test")
    unittest.main()
