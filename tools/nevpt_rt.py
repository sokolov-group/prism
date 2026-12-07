import os
import sys
import csv
import numpy as np
from prism import nevpt
from pyscf.tools import cubegen

def real_time_prop(nevpt, evec, etot):

    # Check if real-time propagation is implemented for the selected method
    if not (nevpt.method_type == "qd"): 
        raise Exception("Unrecognized methods for the Charge Migration!")

    # Eigenvectors 
    evec = np.array(evec)
    
    rdms = np.asarray(nevpt.make_rdm1(rdm_type="all"))
    evec = fix_evec_phase_rdm(evec, rdms)
    
    evec_shape = etot.shape[0]
    
    # Energy difference
    e_diff = etot - etot[0]

    init_cond = None
    if nevpt.rt_init_cond is not None:
        init_cond = compute_init_cond_eigenstate(nevpt, evec_shape)
    else:
        raise Exception("Initial conditions are not provided for the Charge Migration!")

    # Transform initial conditions from the eignstate basis to the QD-NEVPT2  basis
    #wfn = np.dot(evec, init_cond)
    #wfn = init_cond.copy()
    
    t = 0.0

    time_step = nevpt.time_step

    print ("     Time             Norm(wfn)             E, a.u.     ")
    print ("--------------------------------------------------------")
    sys.stdout.flush()

    if nevpt.rt_prop_method == "exact":
        wfn = init_cond.copy()
        H_eff  = np.diag(etot)

    # wavefunction at t=0
    wfn0 = wfn.copy()

    with open('auto_correlation.csv', 'w') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Time (a.u.)', 'Auto-correlation \n'])
   
    dipole_csv = open("dipole_moment.csv", "w", newline="")
    dipole_writer = csv.writer(dipole_csv)
    dipole_writer.writerow(["Time (a.u.)", "Dipole_Mom_X", "Dipole_Mom_Y", "Dipole_Mom_Z", "Total_Dipole_Mom"])
    
    requested_states = np.where(np.abs(nevpt.rt_init_cond) > 1e-12)[0]
    with open("state_population.csv", "w", newline="") as pop_file:
        pop_writer = csv.writer(pop_file)
        #header = ["Time_au"] + "State_{i+1}_Population" for i in requested_states]
        #pop_writer.writerow(header)
    
    # Store autocorrelation data
    time_data = []
    autocorrelation_data = []

    while t < nevpt.rt_tmax:

        # Check the norm of the wavefunction, the energy
        wfn_norm = np.linalg.norm(wfn)

        # Calculate Energy at given time
        E = np.dot(wfn.T.conjugate(), np.dot(H_eff,wfn))    

        # Calculate Auto-correlation function => <wfn(t=0)|wfn(t)>
        A = np.dot(np.conj(wfn0.T),wfn)

        time_data.append(t)
        autocorrelation_data.append(abs(A))
        
        # Calculate the population in Eigen state basis => |c_i|**2
        p = np.abs(wfn)**2

        # Print only the states 
        with open("state_population.csv", "a", newline="") as pop_file:
            pop_writer = csv.writer(pop_file)
            row = [t] + [p[i] for i in requested_states]
            pop_writer.writerow(row)

        # time-dependent rdm 
        #if nevpt.density == True and int(t // time_step) % nevpt.print_step == 0:
        #if nevpt.density == True and any(abs(t - target_time) <= time_step / 2 for target_time in [0.0, 125.0, 210.0, 310.0, 412.0]):
        if nevpt.density and any(abs(t - target_time) <= time_step / 2 for target_time in nevpt.density_plot):

            # Time-dependent RDM for hole density
            td_rdm1(nevpt, wfn, evec, t)
            #td_rdm1_spin(nevpt, wfn, t)
            #td_rdm1_check(nevpt, wfn, evec, t)
    
            # Time-dependent dipole moment
            #dipmom_x, dipmom_y, dipmom_z, td_dip_total = td_dip_mom(nevpt, e_diff, wfn, t)
        
            # Print dipole moments in CSV file
            #dipole_writer.writerow([t, dipmom_x, dipmom_y, dipmom_z, td_dip_total])

        # Print propagation info
        print (" %10.6f         %10.6e           %10.6f" % (t, wfn_norm, E))
        sys.stdout.flush()
        
        if int(t // time_step) % nevpt.print_step == 0:    

            # write autocorrelation function in every 50 steps
            with open('auto_correlation.csv', 'a') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([t, abs(A)])

        if nevpt.rt_prop_method == "exact":
            wfn = exact_propagator(nevpt, wfn, H_eff)

        t = t + time_step 

    # Autocorrelation function analysis
    autocorrelation_analyze(nevpt, etot, np.asarray(time_data), np.asarray(autocorrelation_data))

    print ("--------------------------------------------------------\n")
    print ("Total number of time steps taken:       %d\n" % int(t / time_step))
    sys.stdout.flush()


def compute_init_cond_eigenstate(nevpt, evec_shape):

    init_cond = nevpt.rt_init_cond

    # Given a user-defined initial guess, calculate wavefunction at t = 0
    if type(init_cond) == tuple or type(init_cond) == list:
        init_cond = np.array(init_cond, dtype='complex')
    else:
        if type(init_cond) != np.ndarray:
            raise Exception("Initial conditions format is not recognized!")

    # Check if the initial conditions vector has the proper length
    if init_cond.shape[0] < evec_shape:
        new_init_cond = np.zeros(evec_shape, dtype='complex')
        new_init_cond[:init_cond.shape[0]] = init_cond
        init_cond = new_init_cond

    # Calculate the norm of initial conditions
    norm = np.linalg.norm(init_cond)
    init_cond /= norm
    nevpt.rt_init_cond = init_cond

    log = nevpt.interface.log
    log.info("\n  RT Initial state amplitudes")
    log.info("    ----------------------------")
    log.info(f"     {'Root':>4}  {'Amplitude':>12}")

    for root, amplitude in enumerate(init_cond, start=1):
        real_amplitude = amplitude.real
        amplitude_text = "0" if real_amplitude == 0 else f"{real_amplitude:+.4e}"
        log.info(f"     {root:4d}  {amplitude_text:>12}")

    log.info("    ----------------------------")
    log.info("")

    return init_cond


def exact_propagator(nevpt, wfn, H_eff):

    time_step = nevpt.time_step

    A = -1j * np.diag(H_eff) * time_step
    A = np.exp(A)

    wfn = A * wfn

    return wfn

def td_rdm1(nevpt, coeff_t, evec, t):

    mc = nevpt.interface.mc
    mf = nevpt.interface.mf
    mol = nevpt.interface.mf.mol 
    mo_coeff = mc.mo_coeff

    # Compute all 1-RDMs
    rdms = nevpt.make_rdm1(rdm_type="all")

    print("RDM dimension =", rdms.shape[-1])
    print("Number of MO columns =", mo_coeff.shape[1])
    print("norm of the rdms = ", np.linalg.norm(rdms))
    print()

    print()
    print("coeff_t = ", coeff_t)
    print()

    # Ground state RDM
    rdm_init = rdms[0,0].copy().real
       
    print("initial wavefunction evec = ", evec)
    print("initial wavefunction evec norm = ", np.linalg.norm(evec))
    print("shape of the evec = ", evec.shape)
    print("shape of the rdms = ", rdms.shape)
    print("shape of the coeff_t = ", coeff_t.shape)

    print()

    #rdm_init = np.einsum("I,J,IJpq->pq", np.conj(evec0), evec0, rdms).real
    evec0 = evec[0]
    print("shape of evec0 = ", evec0.shape)
    print("initial wavefunction evec0 = ", evec0)
    print("initial wavefunction evec0 norm = ", np.linalg.norm(evec0))
    print("shape of the evec0 = ", evec0.shape)
    print("shape of the rdms = ", rdms.shape)
    print()

    #rdm_init = np.einsum("I,J,IJpq->pq", np.conj(evec0), evec0, rdms).real
    #rdm_init = np.einsum("I,J,IJpq->pq", np.conj(evec0), evec0, rdms, optimize=True)
   
    non_init, no_init = np.linalg.eigh(rdm_init)
    rdm_init_diagonal = no_init.conj().T @ rdm_init @ no_init

    print()
    print("type of no_init = ", no_init.dtype)
    print("shape of the no_init = ", no_init.shape)
    print("eigen values of rdm_init = ", non_init)
    print()

    print("shape of the rdm_init = ", rdm_init.shape)
    print("mo_coeff rt= ", mo_coeff)
    print("dtype of rdm_init =", rdm_init.dtype)
    print("rdm_init = ", rdm_init)
    print("shape of the mo_coeff = ", mo_coeff.shape)
    print("dtype of the mo_coeff = ", mo_coeff.dtype)
    print("shape of the rdms = ", rdms.shape)
    print()

    # Time dependent RDM
    #coeff_t = evec.T @ coeff_t
    print("shape of coeff_t in td = ", coeff_t.shape)
    
    td_rdms = np.einsum("I,J,IJpq->pq", np.conj(coeff_t), coeff_t, rdms, optimize=True)

    non_td, no_td = np.linalg.eigh(td_rdms)
    td_rdms_diagonal = no_td.conj().T @ td_rdms @ no_td

    print()
    print("type of no_td = ", no_td.dtype)
    print("shape of the no_td = ", no_td.shape)
    print("eigen values of rdm_td = ", non_td)
    print()

    # Without einsum
#    n_states = coeff_t.shape[0]
#    td_rdms = np.zeros(rdms.shape[2:], dtype=complex)
#
#    for I in range(n_states):
#        for J in range(n_states):
#            td_rdms += np.conj(coeff_t[I]) * rdms[I, J] * coeff_t[J] 
#            #td_rdms += np.conj(coeff_t[I]).T * rdms[I, I] * coeff_t[I] 


    relative_error = (np.linalg.norm(td_rdms - td_rdms.conj().T))
    relative_error1 = np.linalg.norm(td_rdms) - np.linalg.norm(td_rdms.conj().T)
    
    print("Relative Hermiticity error =", relative_error)
    print("Relative Hermiticity error1 =", relative_error1)
   
    print("norm of the td_rdms = ", np.linalg.norm(td_rdms))
    print()
    #td_rdms = td_rdms.real

    print("dtype of td_rdms =", td_rdms.dtype)
    print("shape of the coeff_t = ", coeff_t.shape)
    print("shape of the td_rdms = ", td_rdms.shape)
    print()

    rdm_diff = td_rdms - rdm_init 
    rdm_diff = mo_coeff @ rdm_diff @ mo_coeff.conj().T

    rdm_diff_dia = td_rdms_diagonal - rdm_init_diagonal
    rdm_diff_dia = mo_coeff @ rdm_diff_dia @ mo_coeff.T


    print()
    print("rdmf_dif = ", rdm_diff)

    # diagonalize the time-dependent rdm
    non, no = np.linalg.eigh(rdm_diff)
   
    print()
    mask = np.abs(non) > 1.0e-8 
    print("occupation numbers (|non| > 1e-8) = ", non[mask])

    # print Hole density
    hole_dm = np.zeros_like(rdm_diff)
    particle_dm =  np.zeros_like(rdm_diff)

    for i, occ_change in enumerate(non):

        orb = no[:, i]

        # hole density
        if occ_change > 1.0e-8: #0:
            hole_dm += (occ_change) * np.outer(orb, orb.conj())

        else:
            particle_dm += (-occ_change) * np.outer(orb, orb.conj())

    # Transform densities to the AO basis for cube generation
    hole_dm = mo_coeff @ hole_dm @ mo_coeff.T
    particle_dm = mo_coeff @ particle_dm @ mo_coeff.T

    # cube file generations
    cubegen.density(mol, f"density_rt_{t:010.6f}.cube", rdm_diff, nx=100, ny=100, nz=100)
    #cubegen.density(mol, f"hole_density_rt_{t:010.6f}.cube", hole_dm, nx=100, ny=100, nz=100)
    #cubegen.density(mol, f"particle_density_rt_{t:010.6f}.cube", particle_dm, nx=100, ny=100, nz=100)

    return td_rdms

def fix_evec_phase(evec):
    """Make the largest component of each eigenvector (row) real and positive."""
    V = np.array(evec, dtype=complex)
    for k in range(V.shape[0]):
        j = np.argmax(np.abs(V[k]))
        if abs(V[k, j]) > 1e-10:
            V[k] *= np.conj(V[k, j]) / abs(V[k, j])
    return V


def fix_evec_phase_rdm(evec, rdms, tol=1e-8):
    """Rows of evec are eigenvectors. Make the largest element of the
    ground-state -> state-k transition 1-RDM real and positive."""
    V = np.array(evec, dtype=complex)
    for k in range(1, V.shape[0]):
        g = np.einsum("I,J,IJpq->pq", V[0].conj(), V[k], rdms, optimize=True)
        idx = np.argmax(np.abs(g))
        ref = g.flat[idx]
        if abs(ref) > tol:
            V[k] *= np.conj(ref) / abs(ref)
    return V


def td_dip_mom(nevpt, e_diff, coeff_t, t):

    n_micro_states = len(e_diff)
    dip_mom_ao = nevpt.interface.dip_mom_ao
    mo_coeff = nevpt.interface.mo
    mc = nevpt.interface.mc
    mf = nevpt.interface.mf
    mol = nevpt.interface.mf.mol
    mo_coeff = mc.mo_coeff

    # Compute all 1-RDMs
    rdms = nevpt.make_rdm1()

    rdm_init = rdms[0,0].copy().real
 
    # Time-dependent RDMS
    td_rdms = np.einsum("I,J,IJpq->pq", np.conj(coeff_t).T, coeff_t, rdms).real

    # TODO: need to check dipole moment and td_rdms need in AO or MO basis
    dip_mom_mo = np.zeros_like(dip_mom_ao)
    
    td_dip_total = []

    for d in range(dip_mom_ao.shape[0]):
        dip_mom_mo[d] = (mo_coeff.conj().T @ dip_mom_ao[d] @ mo_coeff)
    
    dip_evec_x = np.einsum('pq,pq->', dip_mom_mo[0], td_rdms)
    dip_evec_y = np.einsum('pq,pq->', dip_mom_mo[1], td_rdms)
    dip_evec_z = np.einsum('pq,pq->', dip_mom_mo[2], td_rdms)

    td_dip_total.append((dip_evec_x + dip_evec_y + dip_evec_z).real)

    print("td_dip_total.append = ", td_dip_total)

    return dip_evec_x, dip_evec_y, dip_evec_z, td_dip_total

def autocorrelation_analyze(nevpt, etot, time_au, autocorrelation):
    """Report energy-group contributions at maxima of the autocorrelation."""
    from scipy.signal import find_peaks

    log = nevpt.interface.log
    energies = np.asarray(etot, dtype=float).ravel()  # Hartree
    initial = np.asarray(nevpt.rt_init_cond, dtype=complex).ravel()
    time_au = np.asarray(time_au, dtype=float)
    autocorrelation = np.asarray(autocorrelation, dtype=float)

    selected = np.abs(initial) > 1e-12
    energies = energies[selected]
    weights = np.abs(initial[selected])**2
    if not len(weights):
        raise ValueError("At least one initial state must be populated.")
    weights /= weights.sum()

    log.info("\n* COMPLEX AUTOCORRELATION ANALYSIS * \n")
    log.info("\nNumber of populated eigenstates: %d", len(energies))
    log.info("Selected energies (Hartree): %s", energies)
    if len(time_au) < 3:
        log.info("Not enough time points to detect maxima.")
        return []

    time_fs = time_au * 0.024188843265857
    dt_fs = np.median(np.diff(time_fs))
    if not np.isfinite(dt_fs) or np.any(np.diff(time_fs) <= 0):
        raise ValueError("Time points must be finite and strictly increasing.")
    peaks, _ = find_peaks(
        autocorrelation, prominence=0.04, distance=max(1, int(0.35 / dt_fs))
    )

    log.info("\n" + "-" * 55)
    log.info("* AUTOCORRELATION MAXIMA * ")
    log.info("-" * 55)
    for number, idx in enumerate(peaks, 1):
        log.info("Peak %d: Time = %.6f fs | |A(t)| = %.6f",
                 number, time_fs[idx], autocorrelation[idx])
    log.info("-" * 55)

    # Preserve the existing grouping: energies rounded to 0.01 Hartree.
    groups, inverse = np.unique(np.round(energies, 2), return_inverse=True)
    keys = [f"{energy:.8f} Hartree (%)" for energy in groups]
    results, details = [], []
    for number, idx in enumerate(peaks, 1):
        state_amplitudes = weights * np.exp(-1j * energies * time_au[idx])
        amplitudes = np.array([state_amplitudes[inverse == j].sum()
                               for j in range(len(groups))])
        total = amplitudes.sum()
        magnitude = abs(total)
        propagated = autocorrelation[idx]
        if not np.isclose(magnitude, propagated, rtol=1e-5, atol=1e-8):
            log.info("Warning at Peak %d: Propagated |A| = %.8f, Reconstructed |A| = %.8f",
                     number, propagated, magnitude)

        if magnitude > 1e-12:
            projected = np.real(amplitudes * total.conjugate())
            signed = 100.0 * projected / magnitude**2
            abs_percent = 100.0 * np.abs(amplitudes) / magnitude
            magnitude_contribution = projected / magnitude
        else:
            signed = np.full(len(groups), np.nan)
            abs_percent = np.full(len(groups), np.nan)
            magnitude_contribution = np.full(len(groups), np.nan)

        row = {"Peak": number, "Time (fs)": time_fs[idx], "|A(t)|": propagated}
        row.update(zip(keys, signed))
        row["Total (%)"] = signed.sum()
        results.append(row)
        details.append((amplitudes, total, abs_percent, signed, magnitude_contribution))

    log.info("\n * DEGENERATE PAIR CONTRIBUTIONS (%%) * \n")
    log.info("-" * 135)
    headers = ["Peak", "Time (fs)", "|A(t)|"] + keys + ["Total (%)"]
    log.info("%s", f"{headers[0]:>5}{headers[1]:>14}{headers[2]:>12}"
             + "".join(f"{header:>26}" for header in headers[3:]))
    log.info("-" * 135)
    for row in results:
        log.info("%s", f"{row['Peak']:>5d}{row['Time (fs)']:>14.6f}{row['|A(t)|']:>12.6f}"
                 + "".join(f"{row[key]:>26.6f}" for key in keys + ["Total (%)"]))

    for row, (amplitudes, total, abs_percent, signed, mag_contrib) in zip(results, details):
        log.info("\n" + "-" * 135)
        log.info("Peak %d | Time = %.6f fs", row["Peak"], row["Time (fs)"])
        log.info("-" * 135)
        log.info("%s", f"{'Energy (Ha)':<16}{'Phase (deg)':>14}{'Real':>14}"
                 f"{'Imag':>14}{'Abs':>14}{'Abs (%)':>14}"
                 f"{'Signed (%)':>14}{'Mag. contrib.':>16}")
        for energy, amplitude, absolute, contribution, mag in zip(
                groups, amplitudes, abs_percent, signed, mag_contrib):
            log.info("%s", f"{energy:<16.8f}{np.degrees(np.angle(amplitude)):>14.3f}"
                     f"{amplitude.real:>14.6f}{amplitude.imag:>14.6f}"
                     f"{abs(amplitude):>14.6f}{absolute:>14.2f}"
                     f"{contribution:>14.2f}{mag:>16.6f}")
        log.info("-" * 135)
        print(f"{'TOTAL':<30}", f"{total.real:>14.6f}", f"{total.imag:>14.6f}", f"{abs(total):>14.6f}")
        print(f"\nA(t) = {total.real:+.6f}{total.imag:+.6f}j")
        print(f"|A(t)| = {abs(total):.6f}")
        print(f"Phase A(t) = {np.degrees(np.angle(total)):.3f} degrees")
        print(f"Total signed percentage = {signed.sum():.2f}%")
        print("Sum of magnitude contributions = ", f"{mag_contrib.sum():.6f}")

    return results
