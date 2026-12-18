# Copyright 2026 Prism Developers. All Rights Reserved.
#
# Licensed under the GNU General Public License v3.0;
# you may not use this file except in compliance with the License.
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.
#
# See the License file for the specific language governing
# permissions and limitations.
#
# Available at https://github.com/sokolov-group/prism
#
# Authors: Carlos E. V. de Moura <carlosevmoura@gmail.com>
#          Alexander Yu. Sokolov <alexander.y.sokolov@gmail.com>
#          James D. Serna <jserna456@gmail.com>
#          Nicholas Y. Chiang <nicholas.yiching.chiang@gmail.com>
#

import numpy as np
from prism.nevpt import integrals
from prism.tools import trans_prop
from prism.solvent import pol_embed
import prism.lib.logger as logger

def kernel(nevpt):

    cput0 = (logger.process_clock(), logger.perf_counter())
    nevpt.log.info("\nComputing NEVPT energies...\n")

    # Initial checks
    initialize(nevpt)

    # Print calculation info
    print_header(nevpt)

    # Transform one- and two-electron integrals
    integrals.transform_integrals(nevpt)

    # Compute state-specific or quasidegenerate NEVPT energy
    nevpt.compute_energy()

    # Compute properties and spin multiplicity
    nevpt.compute_properties()

    # Print results
    print_results(nevpt)

    if nevpt.soc:
        nevpt.log.timer0("total %s calculation" % ("SOC-"+nevpt.method.upper()), *cput0)
    else:
        nevpt.log.timer0("total %s calculation" % nevpt.method.upper(), *cput0)

    osc_str = None
    if "osc_strengths" in nevpt.properties:
        osc_str = nevpt.properties["osc_strengths"]

    return nevpt.e_tot, nevpt.e_corr, osc_str


def initialize(nevpt):

    # Initial checks
    nevpt.method = nevpt.method.lower()
    nevpt.method_type = nevpt.method_type.lower()
    if nevpt.soc is not None:
        nevpt.soc = nevpt.soc.lower()

    if nevpt.method not in ("nevpt2"):
        msg = "Unknown method %s" % nevpt.method
        nevpt.log.info(msg)
        raise Exception(msg)

    if nevpt.nfrozen is None:
        nevpt.nfrozen = 0

    if nevpt.nfrozen > nevpt.ncore:
        msg = "The number of frozen orbitals cannot exceed the number of core orbitals"
        nevpt.log.error(msg)
        raise Exception(msg)
    
    if nevpt.rdm_order not in [0,2]:
         raise ValueError(f"Invalid {'rdm_order'}: '{nevpt.rdm_order}'. Available options are {0,2}.")
     
    avail_shifts = ['imaginary', 'DSRG']
    
    if nevpt.shift_type_m1p is not None and nevpt.shift_type_m1p not in avail_shifts:
        raise ValueError(f"Invalid {'shift_type_m1p'}: '{nevpt.shift_type_m1p}'. Available options are {avail_shifts}.")

    if nevpt.shift_type_p1p is not None and nevpt.shift_type_p1p not in avail_shifts:
        raise ValueError(f"Invalid {'shift_type_p1p'}: '{nevpt.shift_type_p1p}'. Available options are {avail_shifts}.")
    
    if nevpt.shift_type_0p is not None and nevpt.shift_type_0p not in avail_shifts:
        raise ValueError(f"Invalid {'shift_type_0p'}: '{nevpt.shift_type_0p}'. Available options are {avail_shifts}.")


def print_header(nevpt):

    n_states = len(nevpt.ref_wfn_deg)
    n_micro_states = sum(nevpt.ref_wfn_deg)

    ref_df = bool(nevpt.interface.reference_df)
    df = bool(nevpt.interface.with_df)

    # Print general information
    nevpt.log.info("Method:                                            %s" % nevpt.method)
    nevpt.log.info("Method type:                                       %s" % nevpt.method_type)
    nevpt.log.info("Nuclear repulsion energy:                    %20.12f" % nevpt.enuc)
    nevpt.log.info("Number of electrons:                               %d" % nevpt.nelec)
    nevpt.log.info("Number of basis functions:                         %d" % nevpt.nmo)
    nevpt.log.info("Reference wavefunction type:                       %s" % nevpt.interface.reference)
    nevpt.log.info("Number of reference states:                        %d" % n_states)
    nevpt.log.info("Number of reference microstates:                   %d" % n_micro_states)
    nevpt.log.info("Number of frozen orbitals:                         %d" % nevpt.nfrozen)
    nevpt.log.info("Number of core orbitals:                           %d" % nevpt.ncore)
    nevpt.log.info("Number of active orbitals:                         %d" % nevpt.ncas)
    nevpt.log.info("Number of external orbitals:                       %d" % nevpt.nextern)
    nevpt.log.info("Number of active electrons:                        %s" % str(nevpt.ref_nelecas))
    nevpt.log.info("Spin–orbit coupling:                               %s" % str(nevpt.soc))
    nevpt.log.info("G-tensor:                                          %s" % str(nevpt.gtensor))
    if nevpt.gtensor:
        nevpt.log.info("G-tensor origin:                                   %s" % str(nevpt.magnetic_origin_type))
        nevpt.log.info("G-tensor target state:                             %s" % str(nevpt.gtensor_target_state))

    if nevpt.shift_type_p1p is not None:
        nevpt.log.info("Level shift [+1']:                                 %s" % str(nevpt.shift_type_p1p))
    if nevpt.shift_type_m1p is not None:
        nevpt.log.info("Level shift [-1']:                                 %s" % str(nevpt.shift_type_m1p))
    if nevpt.shift_type_0p is not None:
        nevpt.log.info("Level shift [0']:                                  %s" % str(nevpt.shift_type_0p))
    if nevpt.shift_type_0p is not None or nevpt.shift_type_m1p is not None or nevpt.shift_type_p1p is not None:
        nevpt.log.info("Level shift value (a.u.):                          %s" % nevpt.shift_epsilon)

    nevpt.log.info("Reference density fitting?                         %s" % ref_df)
    nevpt.log.info("Correlation density fitting?                       %s" % df)
    nevpt.log.info("Temporary directory path:                          %s" % nevpt.temp_dir)

    nevpt.log.info("\nInternal contraction:                              %s" % "Full (= Partial)")
    nevpt.log.info("Compute singles amplitudes?                        %s" % str(nevpt.compute_singles_amplitudes))
    nevpt.log.info("Overlap truncation parameter (singles):            %.2e" % nevpt.s_thresh_singles)
    nevpt.log.info("Overlap truncation parameter (doubles):            %.2e" % nevpt.s_thresh_doubles)
    if nevpt.compute_singles_amplitudes:
        nevpt.log.info("Projector for the semi-internal amplitudes:        %s" % nevpt.semi_internal_projector)

    nevpt.log.info("\nEinsum Backend:                                    %s" % nevpt.interface.einsum_backend)


def print_results(nevpt):

    h2ev = nevpt.interface.hartree_to_ev
    h2cm = nevpt.interface.hartree_to_inv_cm

    if nevpt.soc:

        evec_soc    = nevpt.h_evec_soc
        S = [round((spin_mult-1)/2,2) for spin_mult in nevpt.spin_mult]
        S_total = []
        ms_total = []

        for i in range(len(S)):
            s = S[i]
            n = int(s*2+1)
            for j in range(n):
                S_total.append(s)
                m = s-j
                ms_total.append(m)

        weight_soc = evec_soc.T * np.conj(evec_soc).T 
        weight_soc = np.real(weight_soc)
        weight_soc_max = np.max(weight_soc, axis=1)
        weight_soc_max_index = np.argmax(weight_soc, axis=1)

        ms_soc_max = []
        for i in range(len(weight_soc_max_index)):
            ms_soc_max.append(ms_total[weight_soc_max_index[i]])
        ms_soc_max = np.array(ms_soc_max)

        S_soc   = np.einsum('ai,ib,bj->aj',np.conj(evec_soc).T , np.diag(S_total) , evec_soc)
        S_soc   = np.diag(np.real(S_soc))


        nevpt.log.info("\nSummary of results for the %s calculation with the %s reference:" % (nevpt.soc.upper()+"-"+nevpt.method_type.upper()+"-"+nevpt.method.upper(), nevpt.interface.reference.upper()))
        nevpt.log.info("Note that S is expected values. ms is is determined from the maximum-weight state.")
        nevpt.log.info("----------------------------------------------------------------------------------------------------------------------------- ")
        nevpt.log.info("  State      S      ms(weight)          E(total)          dE(a.u.)        dE(eV)     dE(nm)          dE(cm-1)      Osc Str. ")
        nevpt.log.info("----------------------------------------------------------------------------------------------------------------------------- ")

    else:
        nevpt.log.info("\nSummary of results for the %s calculation with the %s reference:" % (nevpt.method_type.upper()+"-"+nevpt.method.upper(), nevpt.interface.reference.upper()))
        nevpt.log.info("------------------------------------------------------------------------------------------------------------------")
        nevpt.log.info("  State   (2S+1)            E(total)          dE(a.u.)        dE(eV)      dE(nm)         dE(cm-1)     Osc Str.  ")
        nevpt.log.info("------------------------------------------------------------------------------------------------------------------")

    e_gs = nevpt.e_tot[0]
    e_tot = nevpt.e_tot

    n_states = len(e_tot)

    osc_str = None
    if n_states > 1:
        osc_str = nevpt.properties["osc_strengths"]

    for p in range(n_states):
        deg = 1
        if not nevpt.soc:
            deg = nevpt.spin_mult[p]
        de = nevpt.e_tot[p] - e_gs
        
        if nevpt.pe is not None and p > 0 and nevpt.pe_method == "pert":
            ptss = nevpt.properties["ptss_corrections"]
            ptlr = nevpt.properties["ptlr_corrections"]

            de += (ptss[p - 1] + ptlr[p - 1]) 
        
        de_ev = de * h2ev
    
        de_cm = de * h2cm
        if p == 0 or abs(de) < 1e-5:
            if nevpt.soc:
                nevpt.log.info("%5d  %10.6f  %5.1f(%0.2f)  %20.12f %14.8f %12.4f %12s %14.4f   %12s" % ((p+1), S_soc[p], ms_soc_max[p], weight_soc_max[p], e_tot[p], de, de_ev, " ", de_cm, " "))
            else:
                nevpt.log.info("%5d       %2d      %20.12f %14.8f %12.4f %12s %14.4f   %12s" % ((p+1), deg, e_tot[p], de, de_ev, " ", de_cm, " "))
        else: 
            de_nm = 10000000 / de_cm
            if nevpt.soc:
                nevpt.log.info("%5d  %10.6f  %5.1f(%0.2f)  %20.12f %14.8f %12.4f %12.4f %14.4f    %12.8f" % ((p+1), S_soc[p], ms_soc_max[p], weight_soc_max[p], e_tot[p], de, de_ev, de_nm, de_cm, osc_str[p-1]))
            else:
                nevpt.log.info("%5d       %2d      %20.12f %14.8f %12.4f %12.4f %14.4f   %12.8f" % ((p+1), deg, e_tot[p], de, de_ev, de_nm, de_cm, osc_str[p-1]))
    
    if nevpt.soc:
        nevpt.log.info("-----------------------------------------------------------------------------------------------------------------------------")
    else:
        nevpt.log.info("------------------------------------------------------------------------------------------------------------------")

    # eigenvector analysis for soc
    if nevpt.soc and nevpt.analyze_evec_soc:
        import prism.libsoc.after_soc
        prism.libsoc.after_soc.analyze(nevpt.interface, evec_soc, S)

    if "osc_strengths_full" in nevpt.properties:
        trans_prop.print_osc_strength(nevpt.interface, nevpt.properties["osc_strengths_full"])
        
    if "osc_strengths_full_uncorrected" in nevpt.properties:
        nevpt.log.info('\nUncorrected (no ptSS and no ptLR) Oscillator Strengths below:')
        trans_prop.print_osc_strength(nevpt.interface, nevpt.properties["osc_strengths_full_uncorrected"])
        
    if "ptss_corrections" and "ptlr_corrections" in nevpt.properties and nevpt.verbose >= 5:
        pol_embed.print_pe_results(nevpt, nevpt.properties["ptss_corrections"], nevpt.properties["ptlr_corrections"])
        
    if "magnetic_properties" in nevpt.properties:
        from prism.libsoc import magnetic
        magnetic.print_mag_properties(nevpt.interface, nevpt.properties,  method = nevpt)

def analyze(nevpt, weight_cutoff=0.01):

    n_micro_states = sum(nevpt.ref_wfn_deg)
    if nevpt.compute_ntos:
        if n_micro_states == 1:
            nevpt.log.warn('Only one state provided for NTO analysis.')
        else:
            # GS -> ES only
            trdm = nevpt.make_rdm1(L=1)[1:]
            for state_id, trdm_state in enumerate(trdm, start=1):
                trans_prop.compute_ntos(nevpt.interface, trdm_state, initial_state=1, target_state=state_id+1)

    if nevpt.method_type == "qd":
        from prism.nevpt import qd_nevpt
        qd_nevpt.analyze_eigenvectors(nevpt, weight_cutoff=weight_cutoff)
    
    # For attachment and detachment densities
    if nevpt.ad_density:
        if n_micro_states == 1:
            nevpt.log.warn('Only one state provided for Atachment-Detachment analysis.')
        else:
            # GS -> ES only
            rdm = nevpt.make_rdm1(rdm_type="ss")
            nevpt.log.info("\n ** Attachment and Detachment density analyssis (cutoff > 0.1) **\n")
            for state in range(1, rdm.shape[0]):
                trans_prop.compute_ad_density(nevpt.interface, rdm, state, cube_grid=nevpt.ad_cube_grid, ad_density_cube=nevpt.ad_density_cube)
    
