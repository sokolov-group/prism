#!/usr/bin/env python

"""
Classical MD active-space selection algorithm for H2O.
"""

import prism.tools.active_space as act_space


# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

GEOMETRY_DIRECTORY = "xyz_files_water_md_simul/"

BASIS = "aug-cc-pVQZ"

# Active space
N_ELEC = 4
N_CAS = 16

# Optional manually selected active MOs (1-based).
# Set to None for automatic HOMO/LUMO selection.
ACTIVE_MOS = None

# Geometry selection
MANUAL_GEOMETRY_SELECTION = True
MIN_GEOMETRY = 0
MAX_GEOMETRY = 5

# Algorithm
ALG_METHOD = "initial"

# Polarizable embedding
PE_ENABLED = False

# Alignment output
OUTPUT_DIRECTORY = "aligned_geometries"


# --------------------------------------------------
# INITIALIZE ACTIVE SPACE
# --------------------------------------------------

active_space = act_space.ActiveSpace(
    directory=GEOMETRY_DIRECTORY,
    manual=MANUAL_GEOMETRY_SELECTION,
    min_geometry=MIN_GEOMETRY,
    max_geometry=MAX_GEOMETRY,
    method="rhf",
    basis=BASIS,
    alg_method=ALG_METHOD,
    pe_enabled=PE_ENABLED,
    output_directory=OUTPUT_DIRECTORY,
    nelec=N_ELEC,
    ncas=N_CAS,
    active_mos=ACTIVE_MOS,
)


# --------------------------------------------------
# IDENTIFY GEOMETRIES
# --------------------------------------------------

xyz_files = active_space.get_geometries()


# --------------------------------------------------
# ALIGN GEOMETRIES
# --------------------------------------------------

aligned_files = active_space.stage_and_align(
    xyz_files=xyz_files,
    pe_enabled=PE_ENABLED,
    output_directory=OUTPUT_DIRECTORY,
)


# --------------------------------------------------
# GENERATE HF ORBITALS
# --------------------------------------------------

orbital_results = active_space.run_guess_orbitals(
    xyz_files=aligned_files,
    method="rhf",
    basis=BASIS,
    alg_method=ALG_METHOD,
    pe_enabled=PE_ENABLED,
)


# --------------------------------------------------
# ACTIVE SPACE TRACKING
# --------------------------------------------------

alg_results = active_space.run_algorithm(
    orbitals=orbital_results,
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n======================================")
print("ACTIVE SPACE TRACKING RESULTS")
print("======================================")

print("Algorithm:", alg_results["algorithm"])
print("Selection mode:", alg_results["selection_mode"])
print("Initial active MOs:", alg_results["initial_active_mos"])
print("NCAS:", alg_results["ncas"])
print("NELEC:", alg_results["nelec"])

for result in alg_results["geometries"]:

    print("\nGeometry:", result["geometry"])
    print("Status:", result["status"])
    print("Active MOs:", result["active_mos"])

    if "add" in result:
        print("KEEP:", [i + 1 for i in result["keep"]])
        print("ADD:", [i + 1 for i in result["add"]])
        print("REMOVE:", [i + 1 for i in result["remove"]])

print("\nOverall tracking status:", alg_results["converged"])