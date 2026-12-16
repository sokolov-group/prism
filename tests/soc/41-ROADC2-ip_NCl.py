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
myadc.method = "adc(2)"
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)


interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],  -0.0192268909  , 5)
        self.assertAlmostEqual(E[1],   0.0065240141  , 5)
        self.assertAlmostEqual(E[2],   0.0490047430  , 5)
        self.assertAlmostEqual(E[3],   0.1746983432  , 5)
        self.assertAlmostEqual(E[4],   0.2028676620  , 5)
        self.assertAlmostEqual(E[5],   0.2055986041  , 5)
        self.assertAlmostEqual(E[6],   0.2079244128  , 5)
        self.assertAlmostEqual(E[7],   0.2100764284  , 5)
        self.assertAlmostEqual(E[8],   0.2271944942  , 5)
        self.assertAlmostEqual(E[9],   0.4549508641  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    -0.019229683232, 5)
        self.assertAlmostEqual(en_soc[1],    -0.019228374750, 5)
        self.assertAlmostEqual(en_soc[2],    -0.019228213474, 5)
        self.assertAlmostEqual(en_soc[3],     0.174642731066, 5)
        self.assertAlmostEqual(en_soc[4],     0.174666075173, 5)
        self.assertAlmostEqual(en_soc[5],     0.174672474253, 5)
        self.assertAlmostEqual(en_soc[6],     0.202321308948, 5)
        self.assertAlmostEqual(en_soc[7],     0.202330995364, 5)
        self.assertAlmostEqual(en_soc[8],     0.202897943691, 5)        
        self.assertAlmostEqual(en_soc[9],     0.205623944801, 5)
        self.assertAlmostEqual(en_soc[10],    0.206146279798 , 5)
        self.assertAlmostEqual(en_soc[11],    0.206189654372 , 5)
        self.assertAlmostEqual(en_soc[12],    0.454952850498 , 5)
        self.assertAlmostEqual(en_soc[13],    0.454952876253 , 5)
        self.assertAlmostEqual(en_soc[14],    0.454954885025 , 5)







        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
