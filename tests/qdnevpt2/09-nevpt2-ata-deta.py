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
# Authors: Alexander Yu. Sokolov <alexander.y.sokolov@gmail.com>
#          Carlos E. V. de Moura <carlosevmoura@gmail.com>


import unittest
import numpy as np
import pyscf.gto
import pyscf.scf
import pyscf.mcscf
import prism.interface
import prism.nevpt
from prism.tools import trans_prop

np.set_printoptions(linewidth=150, edgeitems=10, suppress=True)

mol = pyscf.gto.Mole()

mol.atom = [
    ['C', (0.0000000,  0.0000000, -0.6133791)],
    ['O', (0.0000000,  0.0000000,  0.6060734)],
    ['H', (0.0000000,  0.9391300, -1.1555819)],
    ['H', (0.0000000, -0.9391300, -1.1555819)]
]

mol.basis = '6-31+G*'
mol.spin = 0
mol.verbose = 3
mol.build()

# RHF calculation
mf = pyscf.scf.RHF(mol)
mf.conv_tol = 1e-12
ehf = mf.scf()

print("SCF energy: %f\n" % ehf)

# SA-CASSCF reference (3 doublet states)
n_states = 5
weights = np.ones(n_states) / n_states
mc = pyscf.mcscf.CASSCF(mf, 6, 6).state_average_(weights)
mc.conv_tol = 1e-8
mc.conv_tol_grad = 1e-4
mc.mc1step()

# QD-NEVPT2
interface = prism.interface.PYSCF(mf, mc, backend='opt_einsum')
nevpt = prism.nevpt.QDNEVPT(interface)

# Attachment and detachment densities
nevpt.ad_density = True
nevpt.ad_density_cube = False

class KnownValues(unittest.TestCase):

    def test_ad_density(self):

        e_tot, e_corr, osc = nevpt.kernel()

        rdms = nevpt.make_rdm1(rdm_type='ss')

        for state in range(1, rdms.shape[0]):

            de, at = trans_prop.compute_ad_density(
                nevpt.interface, rdms, state,
                cube_grid=nevpt.ad_cube_grid
            )

            # Check attachment and detachment traces
            self.assertAlmostEqual(np.trace(de), np.trace(at), 6)

            # Check density difference reconstruction
            delta = rdms[state] - rdms[0]

            self.assertTrue(np.allclose(at - de, delta))


if __name__ == "__main__":

    print("NEVPT2 attachment-detachment density test")
    unittest.main()


