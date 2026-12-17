import unittest
import numpy as np
import math
import pyscf.gto
from pyscf import adc
from pyscf import scf
import prism.interface



np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [
            ['Ga', (0.0, 0.0, 0.0)]]
mol.basis = 'def2-tzvp'  
mol.symmetry = False
mol.spin = 1
mol.verbose = 1
mol.charge = +2
mol.build()


mf = scf.RHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
myadc.method_type = "ea"
myadc.method = "adc(2)-X"
myadc.conv_tol = 1e-12
myadc.tol_residual = 1e-6
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=7)

interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],  -0.7355868247 , 5)
        self.assertAlmostEqual(E[1],  -0.5261882379 , 5)
        self.assertAlmostEqual(E[2],  -0.5261882379 , 5)
        self.assertAlmostEqual(E[3],  -0.5261882379 , 5)
        self.assertAlmostEqual(E[4],  -0.5247428618 , 5)
        self.assertAlmostEqual(E[5],  -0.5247428618 , 5)
        self.assertAlmostEqual(E[6],  -0.5247428618 , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    -0.529966386835  , 5)
        self.assertAlmostEqual(en_soc[1],    -0.528077312389  , 5)
        self.assertAlmostEqual(en_soc[2],    -0.528077312386  , 5)
        self.assertAlmostEqual(en_soc[3],    -0.528077312384  , 5)
        self.assertAlmostEqual(en_soc[4],    -0.524299163491  , 5)
        self.assertAlmostEqual(en_soc[5],    -0.524299163491  , 5)
        self.assertAlmostEqual(en_soc[6],    -0.524299163487  , 5)
        self.assertAlmostEqual(en_soc[7],    -0.524299163486  , 5)
        self.assertAlmostEqual(en_soc[8],    -0.524299163485  , 5)






        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
