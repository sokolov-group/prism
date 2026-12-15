import unittest
import numpy as np
import pyscf.gto
from pyscf import adc
from pyscf import scf
import prism.interface



np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom =[ 
[ 'N',  (0, 0, 0)],
[ 'Cl',  ( 0, 0, 1.643)] 
]
mol.basis = 'def2-tzvp'  
mol.symmetry = False
mol.spin = 1
mol.verbose = 1
mol.charge = -1
mol.build()


mf = scf.RHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
myadc.method_type = "ip"
myadc.conv_tol = 1e-12
myadc.tol_residual = 1e-6
myadc.method = "adc(3)"
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)


interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.0035697944  , 5)
        self.assertAlmostEqual(E[1],   0.0053778368  , 5)
        self.assertAlmostEqual(E[2],   0.0480295256  , 5)
        self.assertAlmostEqual(E[3],   0.0502301399  , 5)
        self.assertAlmostEqual(E[4],   0.0797182211  , 5)
        self.assertAlmostEqual(E[5],   0.1853306675  , 5)
        self.assertAlmostEqual(E[6],   0.1920986275  , 5)
        self.assertAlmostEqual(E[7],   0.1945239810  , 5)
        self.assertAlmostEqual(E[8],   0.2069355773  , 5)
        self.assertAlmostEqual(E[9],   0.2104832376  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],     0.005373284752 , 5)
        self.assertAlmostEqual(en_soc[1],     0.005374491393 , 5)
        self.assertAlmostEqual(en_soc[2],     0.005376616457 , 5)
        self.assertAlmostEqual(en_soc[3],     0.185330584997 , 5)
        self.assertAlmostEqual(en_soc[4],     0.185332223855 , 5)
        self.assertAlmostEqual(en_soc[5],     0.185332301583 , 5)
        self.assertAlmostEqual(en_soc[6],     0.194463590460 , 5)
        self.assertAlmostEqual(en_soc[7],     0.194465117495 , 5)
        self.assertAlmostEqual(en_soc[8],     0.194525692282 , 5)        
        self.assertAlmostEqual(en_soc[9],     0.210484457974 , 5)
        self.assertAlmostEqual(en_soc[10],     0.210543710563 , 5)
        self.assertAlmostEqual(en_soc[11],     0.210545096753 , 5)








        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
