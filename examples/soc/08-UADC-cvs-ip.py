'''
SOC CVS-IP-UADC calculation for Ar
'''

import numpy as np
import math
import pyscf.gto
import pyscf.scf
import pyscf.mcscf
from pyscf import mcpdft
from pyscf import adc
from pyscf import scf
from pyscf.adc import uadc_ea
import prism.interface


np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [
            ['Ar', (0.0, 0.0, 0.0)]]
mol.basis = 'def2-tzvpd'
mol.symmetry = False
mol.spin = 0
mol.verbose = 4
mol.charge = 0
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
myadc.method_type = "ip"
myadc.ncvs = 5  # Activate cvs code in pyscf. ncvs is an integer defining the index of the core orbital that is expected to be ionized first 
myadc.kernel(nroots=6)

interface = prism.interface.PYSCF(mf) 
#Load interface and myadc into load.sradc 
adc_prism = interface.import_sradc(myadc) 

#Load adc_prism and collect rdm1s, S into SF_OBJECT for SOC calculation
general_sf = adc_prism.import_sf()
general_sf.soc = 'BP' # Possible methods: Breit-Pauli (BP), DKH1 (x2c-1)
general_sf.run_soc()
