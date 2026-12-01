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
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)


interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.import_sf()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   -0.0225063043  , 5)
        self.assertAlmostEqual(E[1],   -0.0138552168  , 5)
        self.assertAlmostEqual(E[2],    0.0246558397  , 5)
        self.assertAlmostEqual(E[3],    0.0392330083  , 5)
        self.assertAlmostEqual(E[4],    0.0660309822  , 5)
        self.assertAlmostEqual(E[5],    0.1691300288  , 5)
        self.assertAlmostEqual(E[6],    0.1770275407  , 5)
        self.assertAlmostEqual(E[7],    0.1855890112  , 5)
        self.assertAlmostEqual(E[8],    0.1906786863  , 5)
        self.assertAlmostEqual(E[9],    0.1913303383  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],   -0.022507131897  , 5)
        self.assertAlmostEqual(en_soc[1],   -0.022507131897  , 5)
        self.assertAlmostEqual(en_soc[2],   -0.022506304263  , 5)
        self.assertAlmostEqual(en_soc[3],    0.169109697763  , 5)
        self.assertAlmostEqual(en_soc[4],    0.169109697763  , 5)
        self.assertAlmostEqual(en_soc[5],    0.169130028813  , 5)
        self.assertAlmostEqual(en_soc[6],    0.185588385130  , 5)
        self.assertAlmostEqual(en_soc[7],    0.185588385130  , 5)
        self.assertAlmostEqual(en_soc[8],    0.185589011213  , 5)        
        self.assertAlmostEqual(en_soc[9],    0.190678686298  , 5)
        self.assertAlmostEqual(en_soc[10],   0.190700471065  , 5)
        self.assertAlmostEqual(en_soc[11],   0.190700471065  , 5)








        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
