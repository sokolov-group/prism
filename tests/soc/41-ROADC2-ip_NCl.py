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
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)


interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "bp"
general_sf.ms_ref_select = 1


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],  -0.0192268899  , 5)
        self.assertAlmostEqual(E[1],   0.0065240149  , 5)
        self.assertAlmostEqual(E[2],   0.0490047470  , 5)
        self.assertAlmostEqual(E[3],   0.1746983464  , 5)
        self.assertAlmostEqual(E[4],   0.2028676608  , 5)
        self.assertAlmostEqual(E[5],   0.2055986034  , 5)
        self.assertAlmostEqual(E[6],   0.2079244153  , 5)
        self.assertAlmostEqual(E[7],   0.2100764277  , 5)
        self.assertAlmostEqual(E[8],   0.2271944937  , 5)
        self.assertAlmostEqual(E[9],   0.4549508648  , 5)



        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    -0.019229682264 , 5)
        self.assertAlmostEqual(en_soc[1],    -0.019228373783 , 5)
        self.assertAlmostEqual(en_soc[2],    -0.019228212507 , 5)
        self.assertAlmostEqual(en_soc[3],     0.174642734249 , 5)
        self.assertAlmostEqual(en_soc[4],     0.174666078359 , 5)
        self.assertAlmostEqual(en_soc[5],     0.174672477441 , 5)
        self.assertAlmostEqual(en_soc[6],     0.202321307792 , 5)
        self.assertAlmostEqual(en_soc[7],     0.202330994212 , 5)
        self.assertAlmostEqual(en_soc[8],     0.202897942473 , 5)        
        self.assertAlmostEqual(en_soc[9],     0.205623944041 , 5)
        self.assertAlmostEqual(en_soc[10],     0.206146278966 , 5)
        self.assertAlmostEqual(en_soc[11],     0.206189653545 , 5)
        self.assertAlmostEqual(en_soc[12],     0.454952851162 , 5)
        self.assertAlmostEqual(en_soc[13],     0.454952876918 , 5)
        self.assertAlmostEqual(en_soc[14],     0.454954885689 , 5)







        


if __name__ == "__main__":
    print("ROADC-ea test")
    unittest.main()
