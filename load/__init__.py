import sys
import os
import numpy as np


class SRADC:
    def __init__(self, interface, adc):

        # General info
        self.interface = interface
        self.log = interface.log
        log = self.log
        self.stdout = interface.stdout
        self.verbose = interface.verbose

        self.log.info("\nImporting SR-ADC from PYSCF...")

        #ADC information
        self.ovlp = interface.ovlp
        self.adc = adc
        self.method_type = adc.method_type.lower()
        self.adc.U = adc._adc_es.U #For uadc_ee.get_spin_square(self.adc) 
        self.U = adc._adc_es.U
        self.E = adc._adc_es.E
        self.P = adc._adc_es.P
        self.X = adc._adc_es.X
        self.roots = len(adc._adc_es.U[0])
        self.nocc_a = adc.nocc_a
        self.nocc_b = adc.nocc_b
        self.nvir_a = adc.nvir_a
        self.nvir_b = adc.nvir_b
        self.nmo_a = adc.nocc_a + adc.nvir_a
        self.nmo_b = adc.nocc_b + adc.nvir_b
        self.ncvs = adc.ncvs

        #MPn ref information
        self.e_corr_MPn = adc.e_corr
        self.scf_energy = adc.scf_energy
        self.E_ref_abs= self.e_corr_MPn + self.scf_energy

        #MO:
        self.mo = adc.mo_coeff.copy()
        self.nmo = len(self.mo[0])

        #Load adc function from interface...
        self.make_rdm1_eigenvectors = self.interface.make_rdm1_eigenvectors
        self.get_spin_square = self.interface.get_spin_square


        #determine number of unpair electron in ADC
        spin = self.interface.mol.spin
        if self.method_type in ("ea", "ip") :
            if spin == 0:
                self.spin = spin+1
            else:
                #if unpair electon larger than zeoro, ea will add beta electron?
                #TODO: Make sure again after pyscf updata spinsquare function for IP EA
                self.spin = spin+1

        elif self.method_type == "ee" :
            self.spin = spin

        #flag
        if self.method_type == "ee":
            self.add_ref_ee = True  #determine whether add ref state or not in SI-EE-ADC calculation
        else:
            self.add_ref_ee = False
        self.use_P = True
        self.P_thresh =  1e-6

        # For SOC
        self.rdm_aabb_ref = None
        self.S_ref = None

    def import_sf(self):

        #Compute RDM1s, S for SOC
        from prism.load import sradc
        sradc.collect_sf(self)

        #Import general_sf for SOC calculation
        import prism.general_sf
        general_sf = prism.general_sf.SF_OBJECT(self.interface, self)
        

        return general_sf


class CASSCF:
    def __init__(self, interface):

        # General info
        self.interface = interface
        self.log = interface.log
        log = self.log
        self.stdout = interface.stdout
        self.verbose = interface.verbose

        self.log.info("\nImporting CASSCF from PYSCF...")


        #CASSCF informtion:
        self.mc                     = interface.mc
        self.mo                     = interface.mo
        self.nmo                    = len(self.mo[0])
        self.ncas                   = interface.ncas              
        self.ncore                  = interface.ncore 
        self.ref_nelecas            = interface.ref_nelecas
        self.e_ref                  = interface.e_ref 
        self.ref_wfn_spin_mult      = interface.ref_wfn_spin_mult 
        self.ref_wfn                = interface.ref_wfn


        # For SOC
        self.rdm_aabb_ref = None
        self.S_ref = None
        self.ms_ref = None
        self.rdm_aabb_plus_ref = None

    def import_sf(self):

        #Compute RDM1s, S for SOC
        from prism.load import casscf
        casscf.collect_sf(self)

        #Import general_sf for SOC calculation
        import prism.general_sf
        general_sf = prism.general_sf.SF_OBJECT(self.interface, self)
        

        return general_sf




