#!/usr/bin/env python

'''
Attachment and detachment densities MS-CASCI/NEVPT2 of COH2
'''

import pyscf.gto
import pyscf.scf
import pyscf.mcscf
import prism.interface
import prism.mr_adc
import prism.nevpt

mol = pyscf.gto.Mole()
mol.atom = [
    ['C', (0.0000000,  0.0000000, -0.6133791)],
    ['O', (0.0000000,  0.0000000,  0.6060734)],
    ['H', (0.0000000,  0.9391300, -1.1555819)],
    ['H', (0.0000000, -0.9391300, -1.1555819)]
]
mol.basis = '6-31+G*'
mol.spin = 0
mol.verbose = 4
mol.build()

# RHF calculation
mf = pyscf.scf.RHF(mol)
mf.conv_tol = 1e-12

ehf = mf.scf()
print("SCF energy: %f\n" % ehf)

# MS-CASCI calculation
n_states = 9
mc = pyscf.mcscf.CASCI(mf, 6, 6)
mc.fcisolver.nroots = n_states
emc = mc.casci()[0]

# NEVPT2 calculation
interface = prism.interface.PYSCF(mf, mc, backend = 'opt_einsum')
nevpt = prism.nevpt.NEVPT(interface)
nevpt.compute_singles_amplitudes = False

# Enable attachment-detachment densities 
nevpt.ad_density = True
nevpt.ad_density_cube = True

e_tot, e_corr, osc = nevpt.kernel()

# Compute and write at-de densities
nevpt.analyze()


