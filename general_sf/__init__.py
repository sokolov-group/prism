import sys
import os
import numpy as np
from prism.libsoc import general_somf
from prism.libsoc import magnetic
from prism.tools import trans_prop
from prism.libsoc import before_soc
from prism.libsoc import after_soc



class SF_OBJECT:
    def __init__(self, interface, method=None, E_ref=None, rdm_aabb_ref=None, S_ref=None, mo=None, ms_ref=None, rdm_aabb_plus_ref=None):
        # General info
        self.interface = interface
        self.log = interface.log
        log = self.log
        log.info("Initializing SF_OBJECT...")
        self.stdout = interface.stdout
        self.verbose = interface.verbose
        self.max_memory = interface.max_memory
        self.ovlp = interface.ovlp
        

        #Spin-free information
        #NECESSARY parapeter of state-interaction calculations
        if method:
            self.E_ref        = method.E_ref
            self.rdm_aabb_ref = method.rdm_aabb_ref
            self.S_ref        = method.S_ref
            self.mo           = method.mo
            if hasattr(method, "spin"):
                self.spin = method.spin
            else:
                self.spin = interface.mol.spin

            if hasattr(method, "ms_ref"):
                self.ms_ref = method.ms_ref
            else:
                self.ms_ref = ms_ref

            if hasattr(method, "rdm_aabb_plus_ref"):
                self.rdm_aabb_plus_ref = method.rdm_aabb_plus_ref
            else:
                self.rdm_aabb_plus_ref = rdm_aabb_plus_ref
        

        else:
            self.E_ref             = E_ref
            self.rdm_aabb_ref      = rdm_aabb_ref
            self.S_ref             = S_ref
            self.mo                = mo
            self.spin              = interface.mol.spin
            self.ms_ref            = ms_ref
            self.rdm_aabb_plus_ref = rdm_aabb_plus_ref

        #before_soc flag
        self.deg_atol = 1e-5 # For rotate_rdm1s_to_ms: Absolute tolerance for determining whether two states have the same energy.
        self.ms_ref_select = None # For get_sf_ref: Select ms=ms_ref_select for state-interaction calculation.

        #create soc flag
        before_soc.create_soc_flag(self)
    

    def run_soc(self, soc_type=None):
        '''
        Run SOC for SR-ADC or CASSCF
        '''
        #Set memory
        self.interface.mol.max_memory = self.max_memory_soc

        if soc_type:
            self.soc = soc_type

        if self.rdm_aabb_plus_ref is not None: #Ms=0 condition
            E_ref = self.E_ref
            rdm_aabb_ref = self.rdm_aabb_ref
            rdm_aabb_plus_ref = self.rdm_aabb_plus_ref
            S_ref = self.S_ref

            if self.save_sf:
                before_soc.write_checkpoint_ms0(self.interface, E_ref, rdm_aabb_ref, rdm_aabb_plus_ref, S_ref, self.mo, name = self.name_sf) 

            #Compute en_soc
            en_soc, evec_soc = general_somf.state_interaction_soc_ms0(self.interface, E_ref, rdm_aabb_ref,  rdm_aabb_plus_ref, S_ref, self.mo, self.soc)

        else:    #Ms is not 0 condition
            if self.ms_ref is None:
                self.log.info("\n\nms_ref is None. Obtaining ms_ref from rdm_aabb_ref...\n")
                before_soc.rotate_rdm1s_to_ms(self)
                sys.stdout.flush()
                E_ref, rdm_aabb_ref, S_ref,  ms_ref = before_soc.get_sf_ref(self, self.spin)
                sys.stdout.flush()
            else:
                E_ref = self.E_ref
                rdm_aabb_ref = self.rdm_aabb_ref
                S_ref = self.S_ref
                ms_ref = self.ms_ref

            if self.save_sf:
                before_soc.write_checkpoint(self, E_ref, rdm_aabb_ref, S_ref, ms_ref, self.mo, name=self.name_sf)

            #Compute en_soc
            en_soc, evec_soc = general_somf.state_interaction_soc(self.interface, E_ref, rdm_aabb_ref, S_ref,  ms_ref, self.mo, self.soc)

        #Compute properties
        self.interface.mo = self.mo #Due to UHF's interface.mo = None. It is only has interface.mo_a and interface.mo_b 
        after_soc.compute_properties(self, en_soc, evec_soc, rdm_aabb_ref, S_ref)
        
        # Print results obtained from ADC
        after_soc.print_result(self, en_soc, evec_soc, S_ref, self.soc, "calculation" )

        #Print properties
        if "osc_strengths_full" in self.properties_soc:
            trans_prop.print_osc_strength(self.interface, self.properties_soc["osc_strengths_full"])
        if "magnetic_properties" in self.properties_soc:
            magnetic.print_mag_properties(self.interface, self.properties_soc,  method = self)

        return en_soc, self.properties_soc["osc_strengths"]


        

