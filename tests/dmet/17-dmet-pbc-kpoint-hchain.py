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
from pyscf.pbc import gto, scf, tools
from prism.dmet import (DMET, LocalIntegrals, KLocalIntegrals, make_cell_fragments,
                        make_fragments)

np.set_printoptions(linewidth=150, edgeitems=10, suppress=True)

# H2 unit cell of a uniform chain at 1.8 bohr, sampled on a 1x1x4 mesh
bond, kmesh = 1.8, [1, 1, 4]
cell = gto.Cell()
cell.atom = [['H', (0.0, 0.0, 0.0)], ['H', (0.0, 0.0, bond)]]
cell.a = np.diag([8.0, 8.0, 2 * bond])
cell.unit = 'B'
cell.basis = 'sto-6g'
cell.verbose = 0
cell.build()
kpts = cell.make_kpts(kmesh)
nkpts = len(kpts)


def run_krhf(exxdiv):
    kmf = scf.KRHF(cell, kpts, exxdiv=exxdiv).density_fit()
    kmf.conv_tol = 1e-12
    kmf.conv_tol_grad = 1e-9
    kmf.kernel()
    return kmf


kmf_none = run_krhf(None)
kmf_ewald = run_krhf('ewald')
print("KRHF energy per cell, exxdiv=None:  %.10f" % kmf_none.e_tot)
print("KRHF energy per cell, exxdiv=ewald: %.10f" % kmf_ewald.e_tot)


def kdmet(kmf, method='FCI', **kwargs):
    ints = KLocalIntegrals(kmf)
    dmet = DMET(ints, make_cell_fragments(ints), True, method=method, sc_method='NONE',
                **kwargs)
    return dmet.oneshot() / nkpts, dmet, ints


# The same lattice as a Gamma-point supercell, localized with the folded k-point orbitals
scell = tools.super_cell(cell, kmesh)
smf = scf.RHF(scell, exxdiv='ewald').density_fit()
smf.conv_tol = 1e-12
smf.conv_tol_grad = 1e-9
smf.kernel()


def gamma_dmet_with_k_orbitals(k_ints):
    phase = k_ints.phase
    ao2lo = np.einsum('Rk,kui,Sk->RuSi', phase, k_ints.ao2lo, phase.conj())
    ao2lo = ao2lo.reshape(nkpts * cell.nao_nr(), k_ints.norb)
    assert abs(ao2lo.imag).max() < 1e-8
    ref = LocalIntegrals(smf, list(range(scell.nao_nr())), 'meta_lowdin')
    rotation = (ref.ao2loc.T @ ref.ovlp @ ao2lo.real).T
    ints = LocalIntegrals(smf, list(range(scell.nao_nr())), 'meta_lowdin',
                          ao_rotation=rotation)
    frags = make_fragments(scell, ints, [[2 * i, 2 * i + 1] for i in range(nkpts)])
    dmet = DMET(ints, frags, False, method='FCI', sc_method='NONE')
    return dmet.oneshot() / nkpts, dmet


class KnownValues(unittest.TestCase):

    def test_rhf_identity(self):
        # RHF on the reference cell reproduces the k-point mean field per cell.
        for kmf in (kmf_none, kmf_ewald):
            e = kdmet(kmf, fragment_methods={0: 'RHF'})[0]
            self.assertAlmostEqual(e, kmf.e_tot, 8)

    def test_gamma_supercell_agreement(self):
        # Same lattice, local orbitals and bath: k-point and Gamma-point DMET agree.
        self.assertAlmostEqual(smf.e_tot / nkpts, kmf_ewald.e_tot, 7)
        e_k, dmet_k, k_ints = kdmet(kmf_ewald)
        e_g, dmet_g = gamma_dmet_with_k_orbitals(k_ints)
        print("One-shot DMET-FCI per cell, k-point:     %.10f" % e_k)
        print("One-shot DMET-FCI per cell, Gamma point: %.10f" % e_g)
        occ_k = np.sort(dmet_k.bath_spectrum[0]['occupation'][:2])
        occ_g = np.sort(dmet_g.bath_spectrum[0]['occupation'][:2])
        self.assertAlmostEqual(abs(occ_k - occ_g).max(), 0, 7)
        self.assertAlmostEqual(e_k, e_g, 7)

    def test_casscf_cderi(self):
        # CASSCF over the whole cluster takes the three-index integrals and equals FCI.
        e_fci = kdmet(kmf_none)[0]
        e_cas = kdmet(kmf_none, method='CASSCF', ncas=4, nelecas=4)[0]
        self.assertAlmostEqual(e_cas, e_fci, 7)


if __name__ == "__main__":
    print("k-point periodic DMET test")
    unittest.main()
