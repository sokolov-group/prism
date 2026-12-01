import sys
import os
import numpy as np



def collect_sf(sradc_prism):
    '''
    collect 
    sradc_prism.mo
    sradc_prism.rdm_aabb_ref
    sradc_prism.S_ref
    Update
    sradc_prism.mo_b 
    '''
    import prism.lib.logger as logger
    sradc_prism.log = logger.Logger(sradc_prism.stdout, sradc_prism.verbose)
    sradc_prism.log.info("Collecting RDM1s and Spin quantum number...")

    if sradc_prism.add_ref_ee is True:
        sradc_prism.log.info("Employing collect_sf_ee")
        collect_sf_ee(sradc_prism)
    else:
        sradc_prism.log.info("Employing collect_sf_general")
        collect_sf_general(sradc_prism)
    sys.stdout.flush()

def collect_sf_ee(sradc_prism):
    '''
    Save rdm_aabb (in MO_a basis), S, E_ref in sradc_prism for sradc-EE
    '''

    #TO DO: make sure nmo_b is always equal nmo_a
    sradc_prism.log.info("\n*****collect_sf_ee*****")
    sradc_prism.log.info("Condsidering Ref state in rdm...")

    #Parameter
    sradc_prism.E_ref = sradc_prism.E
    n_state = len(sradc_prism.E_ref)
    n_state += 1
    nmo_a = sradc_prism.nmo_a
    nmo_b = sradc_prism.nmo_b
    mo_a = sradc_prism.mo[0]
    mo_b = sradc_prism.mo[1]
    nocc_a = sradc_prism.nocc_a
    nocc_b = sradc_prism.nocc_b
    nvir_a = sradc_prism.nvir_a
    nvir_b = sradc_prism.nvir_b
    ovlp = sradc_prism.ovlp
    U = sradc_prism.U
    P = sradc_prism.P
    X = sradc_prism.X
    E_ref_abs = sradc_prism.E_ref_abs

    #Check ref Energy
    if np.abs(sradc_prism.E_ref[0]) > 0.01:
        sradc_prism.log.info("Take MPn E_ref as ground state energy ")
        sradc_prism.E_ref = np.insert(sradc_prism.E_ref, 0, 0)
    else:
        sradc_prism.log.info("Asume E_ref = lowest sradc energy ")
        E_g = sradc_prism.E_ref[0]
        sradc_prism.E_ref = np.insert(sradc_prism.E_ref, 0, E_g)
    
    #add UHF and MPn energy
    sradc_prism.E_ref += E_ref_abs
    sradc_prism.log.info("E_ref=%s",sradc_prism.E_ref)

    #get S quantum number:
    spin_square, evec_ne = sradc_prism.get_spin_square(sradc_prism.adc)
    S_old_total = (-1 + ( 1 + 4*spin_square)**(1/2) ) /2 
    
    #Include reference state 
    ss_ref, s_ref =  sradc_prism.interface.mf.spin_square() #ss_ref is S(S+1), s_ref = 2S+1
    S_old_ref = (-1 + ( 1 + 4*ss_ref)**(1/2) ) /2
    S_old_total = np.insert(S_old_total, 0, S_old_ref)
    sradc_prism.log.info("S_old_total=")
    sradc_prism.log.info("%s", S_old_total)

    # Calculate Full RDM
    rdm_aabb = np.zeros((2, n_state, n_state, nmo_b, nmo_b))
    rdm_aa = np.zeros((n_state,n_state,nmo_a,nmo_a))
    rdm_bb = np.zeros((n_state,n_state,nmo_b,nmo_b))
    rdm1_ref = sradc_prism.adc.make_ref_rdm1()
    rdm_aa[0,0] = rdm1_ref[0]
    rdm_bb[0,0] = rdm1_ref[1]
    for i in range(n_state-1):   
        #accroding to NTO in prism, X should be <0| |i>
        rdm1_a = X[0][i]
        rdm1_b = X[1][i]
        rdm_aa[0,i+1] = rdm1_a
        rdm_bb[0,i+1] = rdm1_b
        rdm_aa[i+1,0] = rdm1_a.T
        rdm_bb[i+1,0] = rdm1_b.T
    for i in range(n_state-1):
        for j in range(n_state-1):
            rdm1_a, rdm1_b = sradc_prism.make_rdm1_eigenvectors(sradc_prism.adc,U[:,i], U[:,j])
            rdm_aa[i+1,j+1] = rdm1_a    
            rdm_bb[i+1,j+1] = rdm1_b

    #Transform rdm_bb in mo_a basis
    sradc_prism.log.info("Transforming rdm_bb in mo_a basis")
    rdm_bb_ao = np.einsum('ai,IJib,bj->IJaj',mo_b,rdm_bb,mo_b.T)
    CTS = mo_a.T @ ovlp
    SC =  ovlp @ mo_a
    rdm_bb_mo_a = np.einsum('ai,IJib,bj->IJaj',CTS, rdm_bb_ao ,SC)
    rdm_aabb[0] += rdm_aa
    rdm_aabb[1] += rdm_bb_mo_a

    #Save NECESSARY parameter of state-interaction calculations
    sradc_prism.mo = mo_a
    sradc_prism.rdm_aabb_ref = rdm_aabb
    sradc_prism.S_ref = S_old_total

    return sradc_prism.rdm_aabb_ref, sradc_prism.S_ref, sradc_prism.E_ref
    
def collect_sf_general(sradc_prism):
    '''
    Save rdm_aabb (in MO_a basis), S, E_ref in sradc_prism for sradc-IP, EA, CVS-sradc-IP and sradc-EE(witout ref state)
    '''
    sradc_prism.log.info("\n*****collect_sf_general*****")
    #TO DO: make sure nmo_b is always equal nmo_a

    #Parameter
    sradc_prism.E_ref = sradc_prism.E #Initialize spin-free energy
    n_state = len(sradc_prism.E_ref)
    nmo_a = sradc_prism.nmo_a
    nmo_b = sradc_prism.nmo_b
    mo_a = sradc_prism.mo[0]
    mo_b = sradc_prism.mo[1]
    ovlp = sradc_prism.ovlp
    U = sradc_prism.U
    P = sradc_prism.P
    spin_sradc = sradc_prism.spin

    # Calculate Full RDM
    rdm_aabb = np.zeros((2, n_state, n_state, nmo_b, nmo_b))
    rdm_aa = np.zeros((n_state,n_state,nmo_a,nmo_a))
    rdm_bb = np.zeros((n_state,n_state,nmo_b,nmo_b))
    for i in range(n_state):
        for j in range(n_state):
            if sradc_prism.ncvs:
                rdm1_a, rdm1_b = sradc_prism.make_rdm1_eigenvectors(sradc_prism.adc,U[:,i], U[:,j])
            else:
                if sradc_prism.method_type == "ea" :
                    rdm1_a, rdm1_b = sradc_prism.make_rdm1_eigenvectors(sradc_prism.adc,U[:,i], U[:,j])
                elif sradc_prism.method_type == "ee" :
                    rdm1_a, rdm1_b = sradc_prism.make_rdm1_eigenvectors(sradc_prism.adc,U[:,i], U[:,j])
                elif sradc_prism.method_type == 'ip':
                    #flip make_rdm
                    rdm1_a, rdm1_b = sradc_prism.make_rdm1_eigenvectors(sradc_prism.adc,U[:,j], U[:,i])
            
            rdm_aa[i,j] = rdm1_a    
            rdm_bb[i,j] = rdm1_b

    #Transform rdm_bb in mo_a basis
    sradc_prism.log.info("Transforming rdm_bb in mo_a basis")
    rdm_bb_ao = np.einsum('ai,IJib,bj->IJaj',mo_b,rdm_bb,mo_b.T)
    CTS = mo_a.T @ ovlp
    SC =  ovlp @ mo_a
    rdm_bb_mo_a = np.einsum('ai,IJib,bj->IJaj',CTS, rdm_bb_ao ,SC)
    rdm_aabb[0] += rdm_aa
    rdm_aabb[1] += rdm_bb_mo_a

    #get S quantum number:
    S_old_total = np.zeros(n_state)
    if sradc_prism.get_spin_square:
        spin_square, evec_ne = sradc_prism.get_spin_square(sradc_prism.adc)
        S_old_total = (-1 + ( 1 + 4*spin_square)**(1/2) ) /2 

    else:
        S_old = round(spin_sradc/2 , 2) 
        # If spec factor too low, spin should be different
        if sradc_prism.use_P is True:
            sradc_prism.log.info("Use P to find S quantum number")
            sradc_prism.log.info("P_thresh=%s", sradc_prism.P_thresh) 
            for i in range(n_state):
                if P[i] > sradc_prism.P_thresh:
                    S_old_total[i] = S_old
                else:
                    S_old_total[i] = S_old + 1
        else:
            sradc_prism.log.info("Use trdm to find S quantum number")
            sradc_prism.log.info("P_thresh=%s", adc_prism.P_thresh)
            if P[0] > sradc_prism.P_thresh:
                S_old_total[0] = S_old
            else:
                S_old_total[0] = S_old + 1
            
            for i in range(n_state-1):
                trdm = rdm_aabb[0,0,i+1] + rdm_aabb[1,0,i+1]
                if np.linalg.norm(trdm) < 1:
                    S_old_total[i+1] = S_old_total[0]+1
                else:
                    S_old_total[i+1] = S_old_total[0]

    sradc_prism.log.info("S_ref_old=")
    sradc_prism.log.info("%s", S_old_total)
    
    #Save NECESSARY parameter of state-interaction calculations
    sradc_prism.mo = mo_a
    sradc_prism.rdm_aabb_ref = rdm_aabb
    sradc_prism.S_ref = S_old_total

    return sradc_prism.rdm_aabb_ref, sradc_prism.S_ref, sradc_prism.E_ref
        












        