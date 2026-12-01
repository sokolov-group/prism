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
general_sf = adc_prism.import_sf()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.0037859270  , 5)
        self.assertAlmostEqual(E[1],   0.0045468697  , 5)
        self.assertAlmostEqual(E[2],   0.0463302321  , 5)
        self.assertAlmostEqual(E[3],   0.0502551025  , 5)
        self.assertAlmostEqual(E[4],   0.0765749775  , 5)
        self.assertAlmostEqual(E[5],   0.1852628512  , 5)
        self.assertAlmostEqual(E[6],   0.1924477291  , 5)
        self.assertAlmostEqual(E[7],   0.1928780402  , 5)
        self.assertAlmostEqual(E[8],   0.2069533580  , 5)
        self.assertAlmostEqual(E[9],   0.2103389210  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    0.004544807422 , 5)
        self.assertAlmostEqual(en_soc[1],    0.004545795051 , 5)
        self.assertAlmostEqual(en_soc[2],    0.004545874058 , 5)
        self.assertAlmostEqual(en_soc[3],    0.185262663033 , 5)
        self.assertAlmostEqual(en_soc[4],    0.185262663094 , 5)
        self.assertAlmostEqual(en_soc[5],    0.185262851199 , 5)
        self.assertAlmostEqual(en_soc[6],    0.192844711538 , 5)
        self.assertAlmostEqual(en_soc[7],    0.192845613372 , 5)
        self.assertAlmostEqual(en_soc[8],    0.192879035849 , 5)        
        self.assertAlmostEqual(en_soc[9],    0.210339995653 , 5)
        self.assertAlmostEqual(en_soc[10],   0.210372437865 , 5)
        self.assertAlmostEqual(en_soc[11],   0.210373598235 , 5)








        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
