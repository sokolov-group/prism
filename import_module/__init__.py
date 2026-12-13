import sys
import os
import numpy as np
from prism.import_module import casscf
from prism.import_module import sradc
import prism.general_sf


class SRADC:
    def __init__(self, interface, adc):

        # General info
        self.interface = interface
        self.log = interface.log
        log = self.log
        self.stdout = interface.stdout
        self.verbose = interface.verbose

        self.log.info("\nImporting prism.import_module.SRADC...")

        # ADC information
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

        # MPn ref information
        self.e_corr_MPn = adc.e_corr
        self.scf_energy = adc.scf_energy
        self.E_ref_abs= self.e_corr_MPn + self.scf_energy

        # MO:
        self.mo = adc.mo_coeff.copy()
        self.nmo = len(self.mo[0])

        # Load adc function from interface...
        self.make_rdm1_eigenvectors = self.interface.make_rdm1_eigenvectors
        self.make_rdm1_symm_eigenvectors = self.interface.make_rdm1_symm_eigenvectors
        self.get_spin_square = self.interface.get_spin_square


        # Determine number of unpair electron in ADC
        spin = self.interface.mol.spin
        if self.method_type in ("ea", "ip") :
            self.spin = spin+1

        elif self.method_type == "ee" :
            self.spin = spin

        # Flag
        if self.method_type == "ee":
            self.add_ref_ee = True  #determine whether add ref state or not in SI-EE-ADC calculation
        else:
            self.add_ref_ee = False
        self.use_P = True
        self.P_thresh =  1e-6

        # For SOC
        self.rdm_aabb_ref = None
        self.S_ref = None

    def init_soc(self):

        # Compute RDM1s, S for SOC
        sradc.collect_sf(self)

        # Import general_sf for SOC calculation
        general_sf = prism.general_sf.GENERAL_SF(self.interface, self)
        

        return general_sf


class CASSCF:
    def __init__(self, interface):

        # General info
        self.interface = interface
        self.log = interface.log
        log = self.log
        self.stdout = interface.stdout
        self.verbose = interface.verbose

        self.log.info("\nImporting prism.import_module.CASSCF...")


        # CASSCF informtion:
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

    def init_soc(self):

        # Compute RDM1s, S for SOC
        casscf.collect_sf(self)

        # Import general_sf for SOC calculation
        general_sf = prism.general_sf.GENERAL_SF(self.interface, self)
        

        return general_sf




