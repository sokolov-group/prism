import numpy as np
import unittest
import pyscf.gto
import prism.interface
from pyscf import adc
from pyscf import scf
import prism.interface


np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [ 
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]
]
mol.basis = 'def2-tzvp' #'6-31g'
mol.symmetry = False
mol.spin = 1
mol.charge = 0
mol.verbose = 1
mol.build()


mf = scf.RHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()
mf.analyze()

myadc = adc.ADC(mf)
myadc.method_type = "ee"
myadc.method = "adc(3)"
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=2)



interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "bp"
general_sf.gtensor = True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.1028090519, 5)
        self.assertAlmostEqual(E[1],   0.1028090519, 5)

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0], -1792.070177973685 , 5)
        self.assertAlmostEqual(en_soc[1], -1792.070177973684 , 5)
        self.assertAlmostEqual(en_soc[2], -1791.968092360243 , 5)
        self.assertAlmostEqual(en_soc[3], -1791.968092360242 , 5)
        self.assertAlmostEqual(en_soc[4], -1791.966623103379 , 5)
        self.assertAlmostEqual(en_soc[5], -1791.966623103377 , 5)

        g_factor_all = general_sf.properties_soc["g-factors"]
        g_factor = g_factor_all[0]
        self.assertAlmostEqual(g_factor[0], 1.981429, 5)
        self.assertAlmostEqual(g_factor[1], 1.981429, 5)
        self.assertAlmostEqual(g_factor[2], 2.002173, 5)


        


if __name__ == "__main__":
    print("ROADC-ee test")
    unittest.main()