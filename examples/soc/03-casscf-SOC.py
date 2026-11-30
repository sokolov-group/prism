'''
SOC CASSCF calculation for ZnH
'''

import numpy as np
import math
import pyscf.gto
import pyscf.scf
import pyscf.mcscf
import prism.interface
import prism.mr_adc
import prism.nevpt
import time

np.set_printoptions(linewidth=150, edgeitems=10, suppress=True)
mol = pyscf.gto.Mole()
mol.atom = [
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]]
mol.basis = 'def2-tzvp'
mol.symmetry = False
mol.spin = 1
mol.verbose = 4
mol.build()


# RDFT calculation
mf = pyscf.scf.RKS(mol).x2c()
mf.xc = "bp86"
ehf = mf.scf()
mf.analyze()

# SA-CASSCF calculation
n_states = 3
weights = np.ones(n_states)/n_states
mc = pyscf.mcscf.CASSCF(mf, 5, 3).state_average_(weights)
mc.conv_tol = 1e-11
mc.conv_tol_grad = 1e-6
emc = mc.mc1step()[0]
mc.analyze()


interface = prism.interface.PYSCF(mf, mc, backend = 'opt_einsum')

#Load interface in to SF_OBJECT for SOC calculation
casscf_prism = interface.import_casscf() 

#Load casscf_prism and collect rdm1s, S into SF_OBJECT for SOC calculation
general_sf = casscf_prism.import_sf()
general_sf.save_sf = True
general_sf.analyze_evec_soc = True #For soc eigenvector analysis
general_sf.run_soc("x2c-1") # Possible methods: Breit-Pauli (BP), DKH1 (x2c-1)
