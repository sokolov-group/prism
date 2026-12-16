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
myadc.method = "adc(2)"
myadc.approx_trans_moments = False
E,U,P,X = myadc.kernel(nroots=6)

interface = prism.interface.PYSCF(mf)
adc_prism = interface.import_sradc(myadc)
general_sf = adc_prism.init_soc()
general_sf.soc = "BP"
general_sf.gtensor = True




class KnownValues(unittest.TestCase):

    def test_pyscf(self):
        self.assertAlmostEqual(E[0],  -0.2822636116, 5)
        self.assertAlmostEqual(E[1],  -0.2822636074, 5)
        self.assertAlmostEqual(E[2],  -0.1729205553, 5)
        self.assertAlmostEqual(E[3],  -0.1729205553, 5)
        self.assertAlmostEqual(E[4],  -0.1729205541, 5)
        self.assertAlmostEqual(E[5],  -0.1729205540, 5)



        

    def test_prism(self):

        en_soc, osc_str_soc = general_sf.run_soc()

        self.assertAlmostEqual(en_soc[0],     -0.282270798152, 5)
        self.assertAlmostEqual(en_soc[1],     -0.282270798152, 5)
        self.assertAlmostEqual(en_soc[2],     -0.173639671388, 5)
        self.assertAlmostEqual(en_soc[3],     -0.173639671388, 5)
        self.assertAlmostEqual(en_soc[4],     -0.172194252692, 5)
        self.assertAlmostEqual(en_soc[5],     -0.172194252692, 5)


        g_factor_all = general_sf.properties_soc["g-factors"]
        g_factor = g_factor_all[0]
        self.assertAlmostEqual(g_factor[0], 1.983837, 5)
        self.assertAlmostEqual(g_factor[1], 1.983837, 5)
        self.assertAlmostEqual(g_factor[2], 2.002186, 5)


        


if __name__ == "__main__":
    print("ADC-ea test")
    unittest.main()
