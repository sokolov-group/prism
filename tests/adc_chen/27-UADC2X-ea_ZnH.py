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
            ['Zn', (0.0, 0.0, 0.0)],
            ['H', (0.0,  0,  1.595 )]]
mol.basis = 'def2-tzvp'
mol.symmetry = False
mol.spin = 0
mol.verbose = 1
mol.charge = +1
mol.build()


mf = scf.UHF(mol).x2c()
mf.conv_tol = 1e-12
mf.kernel()

myadc = adc.ADC(mf)
myadc.method_type = "ea"
myadc.method = "adc(2)-x"
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=10)

interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "BP"
general_sf.gtensor = True


class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],  -0.2865220687, 5)
        self.assertAlmostEqual(E[1],  -0.2865220683, 5)
        self.assertAlmostEqual(E[2],  -0.1775121673, 5)
        self.assertAlmostEqual(E[3],  -0.1775121673, 5)
        self.assertAlmostEqual(E[4],  -0.1775121664, 5)
        self.assertAlmostEqual(E[5],  -0.1775121664, 5)
        self.assertAlmostEqual(E[6],  -0.1181989134, 5)
        self.assertAlmostEqual(E[7],  -0.1181989105, 5)
        self.assertAlmostEqual(E[8],  -0.0430294886, 5)
        self.assertAlmostEqual(E[9],  -0.0430294871, 5)


        

    def test_prism(self):

        en_soc, osc_str_soc = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],    -0.286528211994 , 5)
        self.assertAlmostEqual(en_soc[1],    -0.286528211994 , 5)
        self.assertAlmostEqual(en_soc[2],    -0.178196729886 , 5)
        self.assertAlmostEqual(en_soc[3],    -0.178196729886 , 5)
        self.assertAlmostEqual(en_soc[4],    -0.176822086323 , 5)
        self.assertAlmostEqual(en_soc[5],    -0.176822086323 , 5)
        self.assertAlmostEqual(en_soc[6],    -0.118198376743 , 5)
        self.assertAlmostEqual(en_soc[7],    -0.118198376743 , 5)
        self.assertAlmostEqual(en_soc[8],    -0.043029395876 , 5)
        self.assertAlmostEqual(en_soc[9],    -0.043029395876 , 5)

        g_factor_all = general_sf.properties_soc["g-factors"]
        g_factor = g_factor_all[0]
        self.assertAlmostEqual(g_factor[0], 1.984884, 5)
        self.assertAlmostEqual(g_factor[1], 1.984884, 5)
        self.assertAlmostEqual(g_factor[2], 2.002205, 5)


        


if __name__ == "__main__":
    print("ADC-ea test")
    unittest.main()
