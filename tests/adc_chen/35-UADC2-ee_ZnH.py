import numpy as np
import unittest
import pyscf.gto
import pyscf.scf
import prism.interface
from pyscf import adc
from pyscf import scf



np.set_printoptions(suppress=True)

mol = pyscf.gto.Mole()
mol.atom = [ 
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]
]
mol.basis = 'def2-tzvp' #'6-31g'
#mol.basis = bse.get_basis('ano-rcc-vtzp',fmt='nwchem',header=False) #x2c-tzvpall-2c
mol.symmetry = False
mol.spin = 1
mol.charge = 0
mol.verbose = 1
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
#mf.max_cycle = 1
mf.kernel()
mf.analyze()

myadc = adc.ADC(mf)
myadc.method_type = "ee"
myadc.compute_spin_square = True
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)



interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "BP"
general_sf.gtensor=True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],   0.1083915614 , 5)
        self.assertAlmostEqual(E[1],   0.1083915614 , 5)
        self.assertAlmostEqual(E[2],   0.1742387901 , 5)
        self.assertAlmostEqual(E[3],   0.2260147523 , 5)
        self.assertAlmostEqual(E[4],   0.2260147523 , 5)
        self.assertAlmostEqual(E[5],   0.2338904166 , 5)
        self.assertAlmostEqual(E[6],   0.2502417496 , 5)
        self.assertAlmostEqual(E[7],   0.2502417496 , 5)
        self.assertAlmostEqual(E[8],   0.2672107549 , 5)
        self.assertAlmostEqual(E[9],   0.2728717309 , 5)


        

    def test_prism(self):

        en_soc, properties = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0], -1792.198980902665, 5)
        self.assertAlmostEqual(en_soc[1], -1792.198980902665, 5)
        self.assertAlmostEqual(en_soc[2], -1792.091275531712, 5)
        self.assertAlmostEqual(en_soc[3], -1792.091275531712, 5)
        self.assertAlmostEqual(en_soc[4], -1792.089880663036, 5)
        self.assertAlmostEqual(en_soc[5], -1792.089880663036, 5)
        self.assertAlmostEqual(en_soc[6], -1792.024814814999, 5)
        self.assertAlmostEqual(en_soc[7], -1792.024814814999, 5)
        self.assertAlmostEqual(en_soc[8], -1791.973166804996, 5)
        self.assertAlmostEqual(en_soc[9], -1791.973166804993, 5)
        self.assertAlmostEqual(en_soc[10], -1791.973030930793, 5)
        self.assertAlmostEqual(en_soc[11], -1791.973030930789, 5)
        self.assertAlmostEqual(en_soc[12], -1791.972889329733, 5)
        self.assertAlmostEqual(en_soc[13], -1791.972889329733, 5)
        self.assertAlmostEqual(en_soc[14], -1791.972742592649, 5)
        self.assertAlmostEqual(en_soc[15], -1791.972742592649, 5)
        self.assertAlmostEqual(en_soc[16], -1791.965371646848, 5)
        self.assertAlmostEqual(en_soc[17], -1791.965371646848, 5)
        self.assertAlmostEqual(en_soc[18], -1791.951101847977, 5)
        self.assertAlmostEqual(en_soc[19], -1791.951101847976, 5)
        self.assertAlmostEqual(en_soc[20], -1791.946475803873, 5)
        self.assertAlmostEqual(en_soc[21], -1791.946475803871, 5)
        self.assertAlmostEqual(en_soc[22], -1791.931314182896, 5)
        self.assertAlmostEqual(en_soc[23], -1791.931314182895, 5)
        self.assertAlmostEqual(en_soc[24], -1791.926051362358, 5)
        self.assertAlmostEqual(en_soc[25], -1791.926051362358, 5)


        g_factor_all = general_sf.properties_soc["g-factors"]
        g_factor = g_factor_all[0]
        self.assertAlmostEqual(g_factor[0], 1.985167, 5)
        self.assertAlmostEqual(g_factor[1], 1.985998, 5)
        self.assertAlmostEqual(g_factor[2], 2.002212, 5)


        


if __name__ == "__main__":
    print("ADC-ee test")
    unittest.main()