#!/usr/bin/env python

'''
QD-NEVPT2 attachment and detachment densities for COH2.
'''

import numpy as np
import pyscf.gto
import pyscf.scf
import pyscf.mcscf
import prism.interface
import prism.nevpt

mol = pyscf.gto.Mole()
mol.atom = [
    ['C', (0.0000000,  0.0000000, -0.6133791)],
    ['O', (0.0000000,  0.0000000,  0.6060734)],
    ['H', (0.0000000,  0.9391300, -1.1555819)],
    ['H', (0.0000000, -0.9391300, -1.1555819)]]

mol.basis = '6-31G*'
mol.spin = 0
mol.verbose = 4
mol.build()

# RHF calculation
mf = pyscf.scf.RHF(mol)
mf.conv_tol = 1e-11
mf.kernel()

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

# Compute attachment and detachment densities and generate cube files
nevpt.ad_density = True
nevpt.ad_density_cube = True

e_tot, e_corr, osc = nevpt.kernel()

# Detachment-attachement density calculations
nevpt.analyze()





