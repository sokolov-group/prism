import unittest
import numpy as np

import pyscf.gto
import pyscf.scf
import pyscf.mcscf

import prism.interface
import prism.nevpt

from prism.tools.trans_prop import compute_ad_density

mol = pyscf.gto.Mole()

mol.atom = [
    ['C', (0.0000000,  0.0000000, -0.6133791)],
    ['O', (0.0000000,  0.0000000,  0.6060734)],
    ['H', (0.0000000,  0.9391300, -1.1555819)],
    ['H', (0.0000000, -0.9391300, -1.1555819)]
]

mol.basis = '6-31G*'
mol.spin = 0
mol.verbose = 0
mol.build()

# RHF calculation
mf = pyscf.scf.RHF(mol)
mf.conv_tol = 1e-11
mf.kernel()

# SA-CASSCF reference
n_states = 5
weights = np.ones(n_states) / n_states

mc = pyscf.mcscf.CASSCF(mf, 6, 6).state_average_(weights)

mc.conv_tol = 1e-8
mc.conv_tol_grad = 1e-4
mc.mc1step()

# QD-NEVPT2 calculation
interface = prism.interface.PYSCF(mf, mc, backend='opt_einsum')

nevpt = prism.nevpt.QDNEVPT(interface)

# Enable attachment and detachment densities
nevpt.ad_density = True
nevpt.ad_density_cube = False


class KnownValues(unittest.TestCase):

    def test_ad_density(self):

        e_tot, e_corr, osc = nevpt.kernel()

        # Compute state-specific density matrices
        rdm = nevpt.make_rdm1()

        if rdm.ndim == 4:
            rdm = np.array([rdm[i, i] for i in range(n_states)])

        for state in range(1, n_states):

            de_density, at_density = compute_ad_density(
                interface, rdm, state, (20, 20, 20),
                ad_density_cube=False
            )

            # Original density difference
            delta = rdm[state].real - rdm[0].real

            # Verify density difference reconstruction
            self.assertTrue(
                np.allclose(delta, at_density - de_density)
            )

            # Verify conservation of electron number
            self.assertAlmostEqual(
                np.trace(de_density), np.trace(at_density), 7
            )


if __name__ == "__main__":
    unittest.main()
