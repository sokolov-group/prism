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

omega0 = 0.2762 
T = 341.10          #a.u.
t0 = 170.55         #a.u.
E0 = 0.01
phi = 0.0
tau = 0.0
H0 = H0 = qdnevpt.h_eff

def pump_pulse(t, amp_pump=0.01, omega0=0.2762, T=341.10, phi=0.0):

    """Pump field along its polarization."""

    t = np.asarray(t)
    t0 = T / 2
    envelope = np.cos(np.pi * (t - t0) / T) ** 2
    pump = amp_pump * envelope * np.sin(omega0 * t + phi)

    return np.where((0 < t) & (t < T), pump, 0.0)

def probe_pulse(t, amp_probe = 0.01, omega_probe = 0.2762, delay = 0.0):
    
    """Apply the delta kick at T + delay using the dipole along the probe polarization."""

    probe = amp_probe * np.sin(omega_probe * t + delay)

    return probe



