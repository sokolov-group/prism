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
#         

import os
import sys
import numpy as np
import re

import pyscf
import os
import glob


def get_geometries(directory=None, manual=False, min=None, max=None):
    """
    Identify XYZ geometries for active space selection.

    Parameters
    ----------
    directory : str
        Directory containing XYZ files.
    manual : bool, optional
        If True, manually restrict the geometries using min and max.
        If False, use all available XYZ files.
    min : int, optional
        First geometry index (inclusive).
    max : int, optional
        Last geometry index (inclusive).

    Returns
    -------
    xyz_files : list
        Sorted list of XYZ file paths.
    """

    # Validate directory
    if directory is None:
        raise ValueError(
            "No geometry directory provided. "
            "Please specify a directory containing XYZ files."
        )

    if not os.path.isdir(directory):
        raise ValueError(
            f"Geometry directory '{directory}' does not exist "
            "or is not a directory."
        )

    # Identify XYZ files
    xyz_files = glob.glob(os.path.join(directory, "*.xyz"))

    if not xyz_files:
        raise ValueError(
            f"No XYZ files found in geometry directory '{directory}'."
        )

    # Sort files numerically
    def numerical_key(filepath):
        filename = os.path.basename(filepath)
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.findall(r'\d+|\D+', filename)
        ]

    xyz_files.sort(key=numerical_key)

    # Validate manual selection
    if manual:
        if min is None or max is None:
            raise ValueError(
                "Manual geometry selection requires both 'min' and 'max'."
            )

        if not isinstance(min, int) or not isinstance(max, int):
            raise TypeError("'min' and 'max' must be integers.")

        if min < 0 or max < min:
            raise ValueError(
                "Invalid geometry range. "
                "'min' must be non-negative and 'max' must be >= 'min'."
            )

        if max >= len(xyz_files):
            raise ValueError(
                f"Requested geometry range ({min}, {max}) exceeds "
                f"the number of available XYZ files ({len(xyz_files)})."
            )

        xyz_files = xyz_files[min:max + 1]

    print(f"Geometries selected: {len(xyz_files)}")

    for xyz_file in xyz_files:
        print(f"  - {os.path.basename(xyz_file)}")

    print("Geometry identification complete.\n")

    return xyz_files

def build_molecule(xyz_file, basis):

    mol = pyscf.gto.Mole()
    mol.atom = xyz_file
    mol.basis = basis
    mol.verbose = 4
    mol.build()

    return mol


def run_guess_orbitals(
    xyz_files,
    method="rhf",
    basis="cc-pVDZ",
    alg_method="initial",
    pe_enabled=False,
    density_fit=True,
    jkfit_basis="cc-pvdz-jkfit",
):
    """
    Generate HF orbitals for aligned molecular geometries.

    Parameters
    ----------
    xyz_files : list
        XYZ geometry files. These should already be aligned.

    method : str
        Electronic structure method used to generate orbitals.

    basis : str
        Orbital basis set.

    alg_method : str
        "initial" runs only the first geometry.
        "sequential" runs every geometry.

    pe_enabled : bool
        Whether polarizable embedding is enabled.

    density_fit : bool
        Whether to use density fitting for the HF calculation.

    jkfit_basis : str
        Auxiliary basis used for density fitting.

    Returns
    -------
    results : list
        Molecular orbital information for each geometry.
    """

    if not xyz_files:
        raise ValueError("No XYZ geometries provided.")

    if alg_method not in ("initial", "sequential"):
        raise ValueError(
            "alg_method must be 'initial' or 'sequential'."
        )

    if method.lower() != "rhf":
        raise ValueError(
            f"Unsupported orbital guess method: {method}"
        )

    if alg_method == "initial":
        geometries = [xyz_files[0]]
    else:
        geometries = xyz_files

    results = []

    for xyz_file in geometries:

        print("\n======================================")
        print("HF ORBITAL CALCULATION")
        print("Geometry:", xyz_file)
        print("PE enabled:", pe_enabled)
        print("======================================")

        # Build molecule
        mol = build_molecule(xyz_file, basis)

        # RHF
        mf = pyscf.scf.RHF(mol)

        # Density fitting
        if density_fit:
            mf = mf.density_fit(jkfit_basis)

        # Polarizable embedding
        pe = None

        if pe_enabled:

            from pyscf.solvent.pol_embed import PolEmbed

            pot_file = os.path.splitext(xyz_file)[0] + ".pot"

            if not os.path.isfile(pot_file):
                raise FileNotFoundError(
                    f"PE potential not found: {pot_file}"
                )

            pe = PolEmbed(
                mol,
                {
                    "potfile": pot_file
                }
            )

            mf = pyscf.solvent.PE(mf, pe)

        # SCF output
        mf.verbose = 4

        mf.kernel()

        # Save complete orbital record
        results.append({
            "geometry": xyz_file,
            "mol": mol,
            "mo_coeff": mf.mo_coeff.copy(),
            "mo_energy": mf.mo_energy.copy(),
            "mo_occ": mf.mo_occ.copy(),
            "energy": mf.e_tot,
            "converged": mf.converged,
            "pe": pe,
        })

        print("SCF converged:", mf.converged)
        print("HF energy:", mf.e_tot)

    return results


# XYZ READER
def read_xyz(xyz_file):

    with open(xyz_file, "r") as f:
        lines = f.readlines()

    n = int(lines[0])
    atoms = []
    coords = []

    for line in lines[2:2+n]:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])

    return np.array(coords), atoms


# QUATERNION MATRIX (UNCHANGED)
def build_quaternion_matrix(M):
    S_W = np.zeros((4,4))
    
    S_W[0,0] = M[0,0] + M[1,1] + M[2,2]
    S_W[1,0] = M[1,2] - M[2,1]
    S_W[2,0] = M[2,0] - M[0,2]
    S_W[3,0] = M[0,1] - M[1,0]
    
    S_W[0,1] = M[1,2] - M[2,1]
    S_W[1,1] = M[0,0] - M[1,1] - M[2,2]
    S_W[2,1] = M[0,1] + M[1,0]
    S_W[3,1] = M[0,2] + M[2,0]
    
    S_W[0,2] = M[0,2] - M[2,0]
    S_W[1,2] = M[0,1] + M[1,0]
    S_W[2,2] = -M[0,0] + M[1,1] - M[2,2]
    S_W[3,2] = M[1,2] + M[2,1]
    
    S_W[0,3] = M[0,1] - M[1,0]
    S_W[1,3] = M[0,2] + M[2,0]
    S_W[2,3] = M[1,2] + M[2,1]
    S_W[3,3] = -M[0,0] - M[1,1] + M[2,2]
    
    return S_W


# QUAT → ROTATION MATRIX 
def quaternion_to_rotation_matrix(quat):
    from scipy.spatial.transform import Rotation as R
    
    quat = quat / np.linalg.norm(quat + 1e-15)
    return R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()


# ALIGNMENT 
def align_structure(X, Y):

    com_X = X.mean(axis=0)
    com_Y = Y.mean(axis=0)

    Xc = X - com_X
    Yc = Y - com_Y

    M = Xc.T @ Yc
    S_W = build_quaternion_matrix(M)

    eigval, eigvec = np.linalg.eigh(S_W)
    quat = eigvec[:, np.argmax(eigval)]

    R = quaternion_to_rotation_matrix(quat)

    # explicit translation (IMPORTANT FIX)
    t = com_Y - com_X @ R.T

    def rigid_transform(P):
        return P @ R.T + t

    X_aligned = rigid_transform(X)

    Gx = np.trace(Xc.T @ Xc)
    Gy = np.trace(Yc.T @ Yc)

    resid = (Gx + Gy - 2*np.trace(M @ R)) / Xc.shape[0]

    return X_aligned, R, resid, t


# PE TRANSFORM 
def transform_pot(in_pot, out_pot, R, t):

    with open(in_pot, "r") as f:
        lines = f.readlines()

    out_lines = []

    in_coords = False
    in_mult = False
    in_pol = False

    current_order = None
    skip_count = 0

    for line in lines:

        # SECTION SWITCHING
        if "@COORDINATES" in line:
            in_coords = True
            in_mult = False
            in_pol = False
            out_lines.append(line)
            continue

        if "@MULTIPOLES" in line:
            in_coords = False
            in_mult = True
            in_pol = False
            current_order = None
            skip_count = 0
            out_lines.append(line)
            continue

        if "@POLARIZABILITIES" in line:
            in_coords = False
            in_mult = False
            in_pol = True
            current_order = None
            skip_count = 0
            out_lines.append(line)
            continue

        # COORDINATES
        if in_coords:

            if line.strip().startswith("@") and "@COORDINATES" not in line:
                in_coords = False
                out_lines.append(line)
                continue

            parts = line.split()

            if len(parts) >= 4:
                try:
                    vec = np.array(list(map(float, parts[1:4])))
                    new = vec @ R.T + t

                    parts[1] = f"{new[0]:.8f}"
                    parts[2] = f"{new[1]:.8f}"
                    parts[3] = f"{new[2]:.8f}"

                    out_lines.append(" ".join(parts) + "\n")
                except ValueError:
                    out_lines.append(line)
            else:
                out_lines.append(line)

            continue

        # MULTIPOLES
        if in_mult:

            if line.strip().startswith("@") and "@MULTIPOLES" not in line:
                in_mult = False
                current_order = None
                out_lines.append(line)
                continue

            # ORDER header
            if line.startswith("ORDER"):
                out_lines.append(line)
                current_order = int(line.split()[1])
                skip_count = 1
                continue

            # number of sites
            if skip_count > 0:
                out_lines.append(line)
                skip_count -= 1
                continue

            parts = line.split()

            if len(parts) == 0:
                out_lines.append(line)
                continue

            # ORDER 0 (charges)
            if current_order == 0:
                out_lines.append(line)
                continue

            # ORDER 1 (dipoles)
            if current_order == 1 and len(parts) >= 4:

                mu = np.array(list(map(float, parts[1:4])))
                mu_new = R @ mu 

                parts[1] = f"{mu_new[0]:.8f}"
                parts[2] = f"{mu_new[1]:.8f}"
                parts[3] = f"{mu_new[2]:.8f}"

                out_lines.append(" ".join(parts) + "\n")
                continue

            # ORDER 2 (quadrupoles)
            if current_order == 2 and len(parts) >= 7:

                vals = list(map(float, parts[1:7]))

                Q = np.array([
                    [vals[0], vals[1], vals[2]],
                    [vals[1], vals[3], vals[4]],
                    [vals[2], vals[4], vals[5]]
                ])

                Q_new = R @ Q @ R.T

                vals_new = [
                    Q_new[0,0],
                    Q_new[0,1],
                    Q_new[0,2],
                    Q_new[1,1],
                    Q_new[1,2],
                    Q_new[2,2]
                ]

                for i in range(6):
                    parts[i+1] = f"{vals_new[i]:.8f}"

                out_lines.append(" ".join(parts) + "\n")
                continue

            out_lines.append(line)
            continue

        # POLARIZABILITIES
        if in_pol:

            if line.strip().startswith("@") and "@POLARIZABILITIES" not in line:
                in_pol = False
                current_order = None
                out_lines.append(line)
                continue

            if line.startswith("ORDER"):
                out_lines.append(line)
                current_order = None
                skip_count = 1
                continue

            if skip_count > 0:
                out_lines.append(line)
                skip_count -= 1
                continue

            parts = line.split()

            if len(parts) >= 7:

                vals = list(map(float, parts[1:7]))

                A = np.array([
                    [vals[0], vals[1], vals[2]],
                    [vals[1], vals[3], vals[4]],
                    [vals[2], vals[4], vals[5]]
                ])

                A_new = R @ A @ R.T

                vals_new = [
                    A_new[0,0],
                    A_new[0,1],
                    A_new[0,2],
                    A_new[1,1],
                    A_new[1,2],
                    A_new[2,2]
                ]

                for i in range(6):
                    parts[i+1] = f"{vals_new[i]:.8f}"

                out_lines.append(" ".join(parts) + "\n")
                continue

            out_lines.append(line)
            continue

        # DEFAULT
        out_lines.append(line)

    with open(out_pot, "w") as f:
        f.writelines(out_lines)

def stage_and_align(
    xyz_files,
    pe_enabled=False,
    output_directory="aligned_geometries",
):
    """
    Align molecular geometries to a common reference geometry.

    If PE is enabled, also rotate and translate the corresponding
    polarizable embedding potentials.

    Parameters
    ----------
    xyz_files : list
        List of XYZ geometry file paths.
    pe_enabled : bool
        Whether polarizable embedding is enabled.
    output_directory : str
        Directory where aligned geometries and PE potentials
        will be written.

    Returns
    -------
    aligned_files : list
        Paths to aligned XYZ geometries.
    """

    from pathlib import Path

    output_directory = Path(output_directory)
    output_directory.mkdir(exist_ok=True, parents=True)

    if not xyz_files:
        raise ValueError("No XYZ geometries provided.")

    # Reference geometry (first snapshot)
    P_ref, _ = read_xyz(xyz_files[0])

    aligned_files = []

    for xyz_file in xyz_files:

        xyz_file = Path(xyz_file)

        # Read geometry
        P_snap, atoms = read_xyz(xyz_file)

        # Calculate alignment
        P_aligned, R, resid, t = align_structure(
            P_snap,
            P_ref
        )

        # Output filenames
        output_xyz = output_directory / f"{xyz_file.stem}_aligned.xyz"

        # Write aligned geometry
        with open(output_xyz, "w") as f:

            f.write(f"{len(atoms)}\n")
            f.write("\n")

            for atom, coord in zip(atoms, P_aligned):
                f.write(
                    f"{atom} "
                    f"{coord[0]:.10f} "
                    f"{coord[1]:.10f} "
                    f"{coord[2]:.10f}\n"
                )

        aligned_files.append(str(output_xyz))

        # Transform PE potential if enabled
        if pe_enabled:

            pot_file = xyz_file.with_suffix(".pot")

            if not pot_file.exists():
                raise FileNotFoundError(
                    f"PE potential not found: {pot_file}"
                )

            output_pot = output_directory / f"{xyz_file.stem}_aligned.pot"

            transform_pot(
                pot_file,
                output_pot,
                R,
                t
            )

        print(
            f"[{xyz_file.stem}] aligned | "
            f"RMSD = {np.sqrt(resid):.6f}"
        )

    return aligned_files


def run_algorithm(
    orbitals,
    pe_enabled=False,
    *,
    ncas,
    nelec,
    active_mos=None,
    max_iter=100,
):
    """
    Run the MD ensemble HF projection algorithm for active-space selection.

    The first geometry establishes the reference active space. Each
    subsequent geometry is compared against the immediately preceding
    geometry, and the mapped active space is propagated forward.

    Parameters
    ----------
    orbitals : list
        Orbital records containing:
            geometry, mol, mo_coeff, mo_occ, mo_energy, energy

        IMPORTANT: MOs must have been calculated using aligned geometries.

    pe_enabled : bool
        Whether polarizable embedding is enabled.

    ncas : int
        Number of active spatial orbitals.

    nelec : int
        Number of active electrons.

    active_mos : list, optional
        Manually specified initial active MO indices (1-based).

    max_iter : int
        Maximum number of row-correction iterations.

    Returns
    -------
    results : dict
        Active-space tracking results for each geometry.
    """

    if not orbitals:
        raise ValueError("No orbital information provided.")

    if nelec % 2 != 0:
        raise ValueError("This implementation currently assumes an even number of active electrons.")

    if ncas <= 0 or nelec <= 0 or nelec > 2 * ncas:
        raise ValueError("Invalid ncas/nelec combination.")

    if max_iter < 1:
        raise ValueError("max_iter must be positive.")

    alg_type = "initial" if len(orbitals) == 1 else "sequential"

    print(f"Active space algorithm: {alg_type}")
    print(f"Polarizable embedding: {pe_enabled}")
    print(f"NCAS: {ncas}")
    print(f"NELEC: {nelec}")

    # --------------------------------------------------
    # INITIAL ACTIVE SPACE
    # --------------------------------------------------

    def get_active_window(record):

        occupied = np.where(record["mo_occ"] > 0)[0]
        virtual = np.where(record["mo_occ"] == 0)[0]

        if len(occupied) == 0 or len(virtual) == 0:
            raise ValueError("Could not identify HOMO/LUMO.")

        homo = occupied[-1]
        lumo = virtual[0]

        nocc_active = nelec // 2
        nvirt_active = ncas - nocc_active

        active_occ = np.arange(
            homo - nocc_active + 1,
            homo + 1
        )

        active_virt = np.arange(
            lumo,
            lumo + nvirt_active
        )

        active = np.concatenate((active_occ, active_virt))

        if active[0] < 0 or active[-1] >= len(record["mo_occ"]):
            raise ValueError("Requested active space exceeds available MOs.")

        return active, homo, lumo

    if active_mos is None:

        initial_active, homo, lumo = get_active_window(orbitals[0])

    else:

        if not all(isinstance(i, (int, np.integer)) and i >= 1 for i in active_mos):
            raise ValueError("Manual MO indices must be positive 1-based integers.")

        if len(active_mos) != ncas or len(set(active_mos)) != len(active_mos):
            raise ValueError("active_mos must contain exactly ncas unique indices.")

        initial_active = np.array(sorted(i - 1 for i in active_mos))

        occupied = np.where(orbitals[0]["mo_occ"] > 0)[0]
        virtual = np.where(orbitals[0]["mo_occ"] == 0)[0]

        homo = occupied[-1]
        lumo = virtual[0]

    reference_active = set(initial_active.tolist())

    print("\nINITIAL REFERENCE ACTIVE SPACE")
    print("--------------------------------")
    print("HOMO:", homo + 1)
    print("LUMO:", lumo + 1)
    print("ACTIVE MOs:", sorted(i + 1 for i in reference_active))

    results = []

    # First geometry establishes the reference.
    results.append({
        "geometry": orbitals[0]["geometry"],
        "active_indices": sorted(reference_active),
        "active_mos": sorted(i + 1 for i in reference_active),
        "status": "initial_reference",
    })

    # --------------------------------------------------
    # SEQUENTIAL SNAPSHOT TRACKING
    # --------------------------------------------------

    for k in range(1, len(orbitals)):

        reference = orbitals[k - 1]
        snapshot = orbitals[k]

        print("\n======================================")
        print("TRACKING:", snapshot["geometry"])
        print("REFERENCE:", reference["geometry"])
        print("======================================")

        if "mol" not in reference or "mol" not in snapshot:
            raise ValueError(
                "Orbital records must contain their PySCF 'mol' objects. "
                "Also ensure the orbitals were calculated on aligned geometries."
            )

        # Snapshot's default HOMO/LUMO active window.
        snap_active, homo_snap, lumo_snap = get_active_window(snapshot)
        snap_set = set(snap_active.tolist())

        ref_set = set(reference_active)

        # Cross-geometry MO overlap.
        S_cross = pyscf.gto.intor_cross(
            "int1e_ovlp",
            reference["mol"],
            snapshot["mol"],
        )

        overlap = (
            reference["mo_coeff"].conj().T
            @ S_cross
            @ snapshot["mo_coeff"]
        )

        absS = np.abs(overlap)

        n_ref, n_snap = absS.shape

        print("\nREFERENCE ACTIVE:", sorted(i + 1 for i in ref_set))
        print("SNAPSHOT ACTIVE:", sorted(i + 1 for i in snap_set))

        # --------------------------------------------------
        # COLUMN ANALYSIS
        # --------------------------------------------------

        ladd = set()
        lrem = set()
        lkeep = set()
        lignore = set()

        corr_mo = {}

        for j in range(n_snap):

            i = np.argmax(absS[:, j])

            max_val = absS[i, j]

            row_max_j = np.argmax(absS[i, :])
            row_max = absS[i, row_max_j]

            if i in ref_set:

                if j in snap_set:

                    lkeep.add(j)
                    corr_mo[i] = j

                else:

                    if row_max_j != j and row_max > max_val:
                        pass

                    else:

                        ladd.add(j)
                        corr_mo[i] = j

            else:

                if j in snap_set:
                    lkeep.add(j)

                else:
                    lignore.add(j)

        print("\nAFTER COLUMN ANALYSIS")
        print("----------------------")
        print("KEEP =", sorted(lkeep))
        print("ADD =", sorted(ladd))
        print("REMOVE =", sorted(lrem))
        print("IGNORE =", sorted(lignore))

        # --------------------------------------------------
        # ROW ANALYSIS
        # --------------------------------------------------

        iteration = 0

        while len(ladd) != len(lrem):

            iteration += 1

            if iteration > max_iter:
                print("WARNING: Maximum row-correction iterations reached.")
                break

            old_ladd = ladd.copy()
            old_lrem = lrem.copy()

            # NREM > NADD
            if len(lrem) > len(ladd):

                represented_refs = set()

                for j in lkeep:
                    represented_refs.add(np.argmax(absS[:, j]))

                for j in ladd:
                    represented_refs.add(np.argmax(absS[:, j]))

                missing_refs = ref_set - represented_refs

                for i in missing_refs:

                    j = np.argmax(absS[i, :])

                    if j not in snap_set and j not in ladd:

                        print("Recovering orbital:", i + 1, "with snapshot", j + 1)

                        ladd.add(j)
                        corr_mo[i] = j

                    elif j in snap_set:

                        print("Keeping snapshot orbital:", j + 1)

                        lkeep.add(j)
                        lrem.discard(j)

                    if len(ladd) == len(lrem):
                        break

            # NADD > NREM
            elif len(ladd) > len(lrem):

                print("NADD > NREM: applying second row criterion")

                for j_col in list(ladd):

                    if len(ladd) == len(lrem):
                        break

                    row_idx = np.argmax(absS[:, j_col])
                    row_max_id = np.argmax(absS[row_idx, :])

                    # CASE 1: row maximum already active.
                    if row_max_id in snap_set:

                        print(
                            "Removing ADD orbital",
                            j_col + 1,
                            "row maximum already active:",
                            row_max_id + 1,
                        )

                        ladd.discard(j_col)

                    # CASE 2: replace weakest active orbital.
                    else:

                        snap_active_remaining = sorted(snap_set - lrem)

                        if len(snap_active_remaining) == 0:
                            continue

                        col_as = snap_active_remaining[
                            np.argmax(absS[row_idx, snap_active_remaining])
                        ]

                        print(
                            "Adding REMOVE orbital",
                            col_as + 1,
                            "for ADD orbital",
                            j_col + 1,
                        )

                        lrem.add(col_as)

            # CHECK FOR STALL
            if ladd == old_ladd and lrem == old_lrem:

                print("WARNING: No changes in ladd/lrem. Breaking.")
                break

            print(
                "ROW CORRECTION UPDATE:",
                "NADD =", len(ladd),
                "NREM =", len(lrem),
            )

        print("\nAFTER ROW CORRECTION")
        print("----------------------")
        print("KEEP =", sorted(lkeep))
        print("ADD =", sorted(ladd))
        print("REMOVE =", sorted(lrem))

        # --------------------------------------------------
        # FINAL CLEANUP
        # --------------------------------------------------

        lkeep -= lrem
        ladd -= lkeep
        ladd -= lrem

        final_active = sorted(lkeep | ladd)

        print("\nFINAL MO CLASSIFICATION")
        print("-----------------------")
        print("KEEP   =", sorted(i + 1 for i in lkeep))
        print("ADD    =", sorted(i + 1 for i in ladd))
        print("REMOVE =", sorted(i + 1 for i in lrem))
        print("IGNORE =", sorted(i + 1 for i in lignore))
        print("FINAL ACTIVE SPACE =", [i + 1 for i in final_active])

        if len(final_active) != ncas:
            print(
                f"WARNING: Expected {ncas} active orbitals, "
                f"but obtained {len(final_active)}."
            )

        # --------------------------------------------------
        # UPDATE REFERENCE FOR NEXT SNAPSHOT
        # --------------------------------------------------

        results.append({
            "geometry": snapshot["geometry"],
            "reference_geometry": reference["geometry"],
            "reference_active_indices": sorted(ref_set),
            "reference_active_mos": sorted(i + 1 for i in ref_set),
            "snapshot_active_indices": sorted(snap_set),
            "snapshot_active_mos": sorted(i + 1 for i in snap_set),
            "keep": sorted(lkeep),
            "add": sorted(ladd),
            "remove": sorted(lrem),
            "ignore": sorted(lignore),
            "active_indices": final_active,
            "active_mos": [i + 1 for i in final_active],
            "ncas": len(final_active),
            "nelec": nelec,
            "status": (
                "matched"
                if len(final_active) == ncas
                else "active_space_size_mismatch"
            ),
        })

        # Propagate mapped active space to the next geometry.
        reference_active = set(final_active)

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    results_dict = {
        "algorithm": alg_type,
        "pe_enabled": pe_enabled,
        "selection_mode": "manual" if active_mos is not None else "automatic",
        "ncas": ncas,
        "nelec": nelec,
        "initial_active_indices": sorted(initial_active.tolist()),
        "initial_active_mos": sorted(i + 1 for i in initial_active),
        "geometries": results,
        "converged": all(
            item.get("status") in ("initial_reference", "matched")
            for item in results
        ),
    }

    return results_dict
