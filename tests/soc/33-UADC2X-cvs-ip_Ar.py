import unittest
import numpy as np
import pyscf.gto
import pyscf.scf
from pyscf import adc
from pyscf import scf
import prism.interface


np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [
            ['Ar', (0.0, 0.0, 0.0)]]
mol.basis = 'def2-tzvpd'
mol.symmetry = False
mol.spin = 0
mol.verbose = 1
mol.charge = 0
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
#myadc.conv_tol = 1e-12
#myadc.tol_residual = 1e-6
myadc.method_type = "ip"
myadc.method = "adc(2)-X"
myadc.ncvs = 5
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=6)

interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.import_sf()
general_sf.soc = "BP"


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],    9.1492335569 , 5)
        self.assertAlmostEqual(E[1],    9.1492335569 , 5)
        self.assertAlmostEqual(E[2],    9.1492335569 , 5)
        self.assertAlmostEqual(E[3],    9.1492335569 , 5)
        self.assertAlmostEqual(E[4],    9.1492335569 , 5)
        self.assertAlmostEqual(E[5],    9.1492335569 , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],     9.124306293217   , 5)
        self.assertAlmostEqual(en_soc[1],     9.124306293217   , 5)
        self.assertAlmostEqual(en_soc[2],     9.124306293225   , 5)
        self.assertAlmostEqual(en_soc[3],     9.124306293225   , 5)
        self.assertAlmostEqual(en_soc[4],     9.199088084278   , 5)
        self.assertAlmostEqual(en_soc[5],     9.199088084278   , 5)





        


if __name__ == "__main__":
    print("cvs-ADC-ip test")
    unittest.main()
