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
myadc.method = "adc(2)-X"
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
        self.assertAlmostEqual(E[0],   -0.0229773155  , 5)
        self.assertAlmostEqual(E[1],   -0.0134660337  , 5)
        self.assertAlmostEqual(E[2],    0.0286092717  , 5)
        self.assertAlmostEqual(E[3],    0.0393950391  , 5)
        self.assertAlmostEqual(E[4],    0.0670379087  , 5)
        self.assertAlmostEqual(E[5],    0.1702408250  , 5)
        self.assertAlmostEqual(E[6],    0.1767399136  , 5)
        self.assertAlmostEqual(E[7],    0.1856349334  , 5)
        self.assertAlmostEqual(E[8],    0.1911183866  , 5)
        self.assertAlmostEqual(E[9],    0.1913706452  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    -0.022980285842 , 5)
        self.assertAlmostEqual(en_soc[1],    -0.022980285842 , 5)
        self.assertAlmostEqual(en_soc[2],    -0.022977315470 , 5)
        self.assertAlmostEqual(en_soc[3],     0.170200748665 , 5)
        self.assertAlmostEqual(en_soc[4],     0.170200748665 , 5)
        self.assertAlmostEqual(en_soc[5],     0.170240825007 , 5)
        self.assertAlmostEqual(en_soc[6],     0.185634828593 , 5)
        self.assertAlmostEqual(en_soc[7],     0.185634828593 , 5)
        self.assertAlmostEqual(en_soc[8],     0.185634933420 , 5)        
        self.assertAlmostEqual(en_soc[9],     0.191370645164 , 5)
        self.assertAlmostEqual(en_soc[10],    0.191413796706  , 5)
        self.assertAlmostEqual(en_soc[11],    0.191413796706  , 5)








        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
