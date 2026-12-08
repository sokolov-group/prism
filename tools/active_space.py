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
#          Haden Dickerson <haden.dickerson423@outlook.com>


import glob
import os
import re

import numpy as np
import pyscf


class ActiveSpace:
    """Generate and align orbitals and geometries for active-space selection."""
    #TODO: Generalize so it works with SHARC/NAMD output
    def __init__(
        self,
        directory=None,
        manual=False,
        min_geometry=None,
        max_geometry=None,
        method="rhf",
        basis="cc-pVDZ",
        alg_method="sequential",
        pe_enabled=False,
        output_directory="aligned_geometries",
        nelec=4,
        ncas=4,
        active_mos=None,
        verbose=5,
    ):
        """Initialize geometry, orbital, and active-space selection settings.

        Parameters
        ----------
        active_mos : sequence of int, optional
            Explicit active MO numbers using 1-based indexing. If supplied,
            this selection overrides automatic selection.
        nelec : int, optional
            Number of active electrons in automatic mode. For closed-shell
            RHF, nelec must be even.
        ncas : int, optional
            Number of spatial orbitals in the active space in automatic mode.
        verbose : int, optional
            PySCF verbosity level used for the SCF calculations.
        """
        self.directory = directory
        self.manual = manual
        self.min = min_geometry
        self.max = max_geometry
        self.method = method
        self.basis = basis
        self.alg_method = alg_method
        self.pe_enabled = pe_enabled
        self.output_directory = output_directory
        self.verbose = verbose

        # Keep the user's manual MO selection in 1-based numbering.
        self.active_mos = None
        self.active_indices = None
        self.initial_active_indices = None
        self.selection_mode = "automatic"

        if active_mos is not None:
            if not isinstance(active_mos, (list, tuple, np.ndarray)):
                raise TypeError("active_mos must be a list, tuple, or NumPy array.")
            if len(active_mos) == 0:
                raise ValueError("active_mos cannot be empty.")
            if not all(isinstance(i, (int, np.integer)) and i >= 1 for i in active_mos):
                raise ValueError("active_mos must contain positive 1-based integer MO numbers.")
            if len(set(int(i) for i in active_mos)) != len(active_mos):
                raise ValueError("Duplicate entries are not allowed in active_mos.")

            self.active_mos = sorted(int(i) for i in active_mos)
            self.active_indices = [i - 1 for i in self.active_mos]
            self.initial_active_indices = self.active_indices.copy()
            self.selection_mode = "manual"
            self.nelec = None if nelec is None else int(nelec)
            self.ncas = len(self.active_mos)
        else:
            if not isinstance(nelec, (int, np.integer)) or nelec < 0:
                raise ValueError("nelec must be a non-negative integer.")
            if nelec % 2 != 0:
                raise ValueError(
                    "Automatic selection currently requires an even nelec "
                    "for closed-shell RHF orbitals."
                )
            if not isinstance(ncas, (int, np.integer)) or ncas < 1:
                raise ValueError("ncas must be a positive integer.")
            if ncas < nelec // 2:
                raise ValueError(
                    "ncas must be at least nelec/2 so all active electrons "
                    "can occupy the active orbitals."
                )
            self.nelec = int(nelec)
            self.ncas = int(ncas)

        self.homo = None
        self.lumo = None
        self.frontier_indices = None
        self.n_active_electrons = None
        self.xyz_files = []
        self.orbitals = []
        self.results = None

    @staticmethod
    def _frontier_orbitals(mo_occ):
        """Return HOMO/LUMO indices in both zero- and one-based numbering.

        This helper assumes a conventional closed-shell RHF occupation pattern:
        occupied orbitals have occupation 2 and virtual orbitals occupation 0.
        """
        occupations = np.asarray(mo_occ)
        if occupations.ndim != 1 or not np.isfinite(occupations).all():
            raise ValueError("MO occupations must be a finite one-dimensional array.")

        occupied = np.flatnonzero(occupations > 1.0e-8)
        virtual = np.flatnonzero(occupations <= 1.0e-8)
        if occupied.size == 0 or virtual.size == 0:
            raise ValueError("Could not identify both occupied and virtual orbitals.")
        if np.any(np.diff(occupied) != 1) or np.any(np.diff(virtual) != 1):
            raise ValueError("Automatic frontier selection requires contiguous occupied and virtual MOs.")
        if not np.allclose(occupations[occupied], 2.0, atol=1.0e-8):
            raise ValueError("Automatic frontier selection currently requires closed-shell RHF occupations (2/0).")

        homo = int(occupied[-1])
        lumo = int(virtual[0])
        if lumo != homo + 1:
            raise ValueError("The HOMO and LUMO are not adjacent in the MO ordering.")

        return {
            "homo_index": homo,
            "lumo_index": lumo,
            "homo_mo": homo + 1,
            "lumo_mo": lumo + 1,
            "n_occupied": int(occupied.size),
            "n_virtual": int(virtual.size),
        }

    def _select_active_space(self, mo_occ, nmo):
        """Resolve the active-space MO columns from manual or automatic input."""
        frontier = self._frontier_orbitals(mo_occ)

        if self.selection_mode == "manual":
            indices = self.active_indices.copy()
            if max(indices) >= nmo:
                raise ValueError(
                    f"Selected MO {max(indices) + 1} exceeds the available number of MOs ({nmo})."
                )
        else:
            # Include the highest nelec/2 occupied orbitals, ending at the
            # HOMO, then fill the remaining active orbitals above the HOMO.
            n_active_occupied = self.nelec // 2
            start = frontier["homo_index"] - n_active_occupied + 1
            stop = start + self.ncas

            if start < 0:
                raise ValueError(
                    f"Cannot place {self.nelec} active electrons: only "
                    f"{frontier['n_occupied']} occupied MOs are available."
                )
            if self.ncas < n_active_occupied:
                raise ValueError(
                    f"ncas={self.ncas} is too small for nelec={self.nelec}."
                )
            if stop > nmo:
                raise ValueError(
                    f"Automatic active space exceeds the MO dimension: "
                    f"start MO={start + 1}, ncas={self.ncas}, nmo={nmo}."
                )

            indices = list(range(start, stop))
            selected_electrons = int(round(float(np.sum(np.asarray(mo_occ)[indices]))))
            if selected_electrons != self.nelec:
                raise ValueError(
                    f"The selected active orbitals contain {selected_electrons} "
                    f"electrons, but nelec={self.nelec} was requested. "
                    "Check the RHF occupations and active-space settings."
                )

            self.active_indices = indices.copy()
            self.active_mos = [i + 1 for i in indices]

        self.initial_active_indices = indices.copy()
        self.homo = frontier["homo_mo"]
        self.lumo = frontier["lumo_mo"]
        self.frontier_indices = frontier
        self.n_active_electrons = int(round(float(np.sum(np.asarray(mo_occ)[indices]))))
        return indices, frontier

    def get_geometries(self, directory=None, manual=None, min=None, max=None):
        """
        Identify XYZ geometries for active-space selection.

        Parameters
        ----------
        directory : str, optional
            Directory containing XYZ files.
        manual : bool, optional
            If True, manually restrict geometries using ``min`` and ``max``.
        min : int, optional
            First geometry index (inclusive).
        max : int, optional
            Last geometry index (inclusive).

        Returns
        -------
        list
            Sorted list of XYZ file paths.
        """
        if directory is None:
            directory = self.directory
        if manual is None:
            manual = self.manual
        if min is None:
            min = self.min
        if max is None:
            max = self.max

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

        xyz_files = glob.glob(os.path.join(directory, "*.xyz"))

        if not xyz_files:
            raise ValueError(
                f"No XYZ files found in geometry directory '{directory}'."
            )

        def numerical_key(filepath):
            filename = os.path.basename(filepath)
            return [
                int(part) if part.isdigit() else part.lower()
                for part in re.findall(r"\d+|\D+", filename)
            ]

        xyz_files.sort(key=numerical_key)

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

        self.xyz_files = xyz_files
        return xyz_files

    def build_molecule(self, xyz_file, basis=None):
        """Build a PySCF molecule from an XYZ file."""
        if basis is None:
            basis = self.basis

        mol = pyscf.gto.Mole()
        mol.atom = xyz_file
        mol.basis = basis
        mol.verbose = 4
        mol.build()
        return mol

    
    def run_guess_orbitals(
        self,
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

        geometries = xyz_files

        print(f"Algorithm: {alg_method}")
        print(f"Geometries used for HF calculations: {len(geometries)}")

        results = []

        for xyz_file in geometries:

            print("\n======================================")
            print("HF ORBITAL CALCULATION")
            print("Geometry:", xyz_file)
            print("PE enabled:", pe_enabled)
            print("======================================")

            # Build molecule
            mol = self.build_molecule(xyz_file, basis)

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


    @staticmethod
    def read_xyz(xyz_file):
        """Read coordinates and atom labels from an XYZ file."""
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

    @staticmethod
    def build_quaternion_matrix(M):
        """Build the quaternion matrix used for structure alignment."""
        S_W = np.zeros((4, 4))

        S_W[0, 0] = M[0, 0] + M[1, 1] + M[2, 2]
        S_W[1, 0] = M[1, 2] - M[2, 1]
        S_W[2, 0] = M[2, 0] - M[0, 2]
        S_W[3, 0] = M[0, 1] - M[1, 0]

        S_W[0, 1] = M[1, 2] - M[2, 1]
        S_W[1, 1] = M[0, 0] - M[1, 1] - M[2, 2]
        S_W[2, 1] = M[0, 1] + M[1, 0]
        S_W[3, 1] = M[0, 2] + M[2, 0]

        S_W[0, 2] = M[2, 0] - M[0, 2]
        S_W[1, 2] = M[0, 1] + M[1, 0]
        S_W[2, 2] = -M[0, 0] + M[1, 1] - M[2, 2]
        S_W[3, 2] = M[1, 2] + M[2, 1]

        S_W[0, 3] = M[0, 1] - M[1, 0]
        S_W[1, 3] = M[0, 2] + M[2, 0]
        S_W[2, 3] = M[1, 2] + M[2, 1]
        S_W[3, 3] = -M[0, 0] - M[1, 1] + M[2, 2]

        return S_W

    @staticmethod
    def quaternion_to_rotation_matrix(quat):
        """Convert a quaternion to a SciPy rotation matrix."""
        from scipy.spatial.transform import Rotation as R

        quat = quat / np.linalg.norm(quat + 1e-15)
        return R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()

    def align_structure(self, X, Y):
        """Rigidly align coordinates ``X`` onto reference coordinates ``Y``."""
        com_X = X.mean(axis=0)
        com_Y = Y.mean(axis=0)

        Xc = X - com_X
        Yc = Y - com_Y

        M = Xc.T @ Yc
        S_W = self.build_quaternion_matrix(M)

        eigval, eigvec = np.linalg.eigh(S_W)
        quat = eigvec[:, np.argmax(eigval)]

        R = self.quaternion_to_rotation_matrix(quat)

        t = com_Y - com_X @ R.T

        def rigid_transform(P):
            return P @ R.T + t

        X_aligned = rigid_transform(X)

        Gx = np.trace(Xc.T @ Xc)
        Gy = np.trace(Yc.T @ Yc)

        resid = np.mean(np.sum((X_aligned - Y)**2, axis=1))

        return X_aligned, R, resid, t

    @staticmethod
    def transform_pot(in_pot, out_pot, R, t):
        """Transform coordinates and tensors in a polarizable embedding file."""
        with open(in_pot, "r") as f:
            lines = f.readlines()

        out_lines = []

        in_coords = False
        in_mult = False
        in_pol = False

        current_order = None
        skip_count = 0

        for line in lines:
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

            if in_mult:
                if line.strip().startswith("@") and "@MULTIPOLES" not in line:
                    in_mult = False
                    current_order = None
                    out_lines.append(line)
                    continue

                if line.startswith("ORDER"):
                    out_lines.append(line)
                    current_order = int(line.split()[1])
                    skip_count = 1
                    continue

                if skip_count > 0:
                    out_lines.append(line)
                    skip_count -= 1
                    continue

                parts = line.split()

                if len(parts) == 0:
                    out_lines.append(line)
                    continue

                if current_order == 0:
                    out_lines.append(line)
                    continue

                if current_order == 1 and len(parts) >= 4:
                    mu = np.array(list(map(float, parts[1:4])))
                    mu_new = R @ mu

                    parts[1] = f"{mu_new[0]:.8f}"
                    parts[2] = f"{mu_new[1]:.8f}"
                    parts[3] = f"{mu_new[2]:.8f}"

                    out_lines.append(" ".join(parts) + "\n")
                    continue

                if current_order == 2 and len(parts) >= 7:
                    vals = list(map(float, parts[1:7]))

                    Q = np.array([
                        [vals[0], vals[1], vals[2]],
                        [vals[1], vals[3], vals[4]],
                        [vals[2], vals[4], vals[5]],
                    ])

                    Q_new = R @ Q @ R.T

                    vals_new = [
                        Q_new[0, 0], Q_new[0, 1], Q_new[0, 2],
                        Q_new[1, 1], Q_new[1, 2], Q_new[2, 2],
                    ]

                    for i in range(6):
                        parts[i+1] = f"{vals_new[i]:.8f}"

                    out_lines.append(" ".join(parts) + "\n")
                    continue

                out_lines.append(line)
                continue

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
                        [vals[2], vals[4], vals[5]],
                    ])

                    A_new = R @ A @ R.T

                    vals_new = [
                        A_new[0, 0], A_new[0, 1], A_new[0, 2],
                        A_new[1, 1], A_new[1, 2], A_new[2, 2],
                    ]

                    for i in range(6):
                        parts[i+1] = f"{vals_new[i]:.8f}"

                    out_lines.append(" ".join(parts) + "\n")
                    continue

                out_lines.append(line)
                continue

            out_lines.append(line)

        with open(out_pot, "w") as f:
            f.writelines(out_lines)

    def stage_and_align(self, xyz_files=None, pe_enabled=None, output_directory=None):
        """
        Align molecular geometries to a common reference geometry.

        If polarizable embedding is enabled, corresponding potentials are
        also rotated and translated.

        Parameters
        ----------
        xyz_files : list, optional
            XYZ geometry file paths.
        pe_enabled : bool, optional
            Whether polarizable embedding is enabled.
        output_directory : str, optional
            Directory for aligned geometries and potentials.

        Returns
        -------
        list
            Paths to aligned XYZ geometries.
        """
        from pathlib import Path

        if xyz_files is None:
            xyz_files = self.xyz_files
        if pe_enabled is None:
            pe_enabled = self.pe_enabled
        if output_directory is None:
            output_directory = self.output_directory

        output_directory = Path(output_directory)
        output_directory.mkdir(exist_ok=True, parents=True)

        if not xyz_files:
            raise ValueError("No XYZ geometries provided.")

        P_ref, reference_atoms = self.read_xyz(xyz_files[0])
        aligned_files = []

        for xyz_file in xyz_files:
            xyz_file = Path(xyz_file)

            P_snap, atoms = self.read_xyz(xyz_file)
            if atoms != reference_atoms:
                raise ValueError("All geometries must have the same atom ordering.")
            P_aligned, R, resid, t = self.align_structure(P_snap, P_ref)

            output_xyz = output_directory / f"{xyz_file.stem}_aligned.xyz"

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

            if pe_enabled:
                pot_file = xyz_file.with_suffix(".pot")

                if not pot_file.exists():
                    raise FileNotFoundError(
                        f"PE potential not found: {pot_file}"
                    )

                output_pot = output_directory / f"{xyz_file.stem}_aligned.pot"

                self.transform_pot(pot_file, output_pot, R, t)

            print(
                f"[{xyz_file.stem}] aligned | "
                f"RMSD = {np.sqrt(resid):.6f}"
            )

        self.aligned_files = aligned_files
        return aligned_files

    @staticmethod
    def analyze_overlap(overlap, active_indices):
        """Identify active-space swaps for an explicitly indexed active space.

        ``active_indices`` are zero-based MO coefficient-column indices.
        Rows label reference MOs and columns label sampled MOs.
        """
        values = np.abs(np.asarray(overlap))
        if (values.ndim != 2 or values.shape[0] != values.shape[1]
                or not np.isfinite(values).all()):
            raise ValueError("Expected a finite square full-MO overlap matrix.")

        active_list = [int(i) for i in active_indices]
        if not active_list or len(set(active_list)) != len(active_list):
            raise ValueError("active_indices must be a non-empty sequence of unique indices.")
        if min(active_list) < 0 or max(active_list) >= len(values):
            raise ValueError("Active-space MO indices are outside the overlap matrix.")
        active = set(active_list)

        column_rows = values.argmax(axis=0)
        matches = {}
        for col, row in enumerate(column_rows):
            row = int(row)
            if row not in matches or values[row, col] > values[row, matches[row]]:
                matches[row] = col

        add, remove = set(), set()
        for row, col in matches.items():
            if row in active and col not in active:
                add.add(col)
            elif row not in active and col in active:
                remove.add(col)

        column_add, column_remove = sorted(add), sorted(remove)
        for row in sorted(active):
            if len(add) == len(remove):
                break
            col = int(values[row].argmax())
            if len(remove) > len(add):
                if col not in active:
                    add.add(col)
                else:
                    remove.discard(col)
            else:
                previous = matches.get(row)
                if previous is None:
                    continue
                if col in active and previous not in active:
                    add.discard(previous)
                elif col not in active and previous in active:
                    remove.add(previous)

        return {
            "add": sorted(add),
            "remove": sorted(remove),
            "balanced": len(add) == len(remove),
            "column_add": column_add,
            "column_remove": column_remove,
            "column_matches": matches,
        }

    @staticmethod
    def mo_overlap(reference, sample):
        """Equation (15), using PySCF cross-geometry AO integrals.

        Records contain ``mol`` and full ``mo_coeff`` arrays computed in that
        molecule's coordinate frame. Align geometries BEFORE computing orbitals;
        moving atoms afterward without rotating AO coefficients is invalid.
        """
        ref_mol, mol = reference["mol"], sample["mol"]
        if ([ref_mol.atom_symbol(i) for i in range(ref_mol.natm)] !=
                [mol.atom_symbol(i) for i in range(mol.natm)]):
            raise ValueError("Reference and sample must have identical atom ordering.")
        if ref_mol.cart != mol.cart or ref_mol._basis != mol._basis:
            raise ValueError("Reference and sample must use the same AO basis.")
        left, right = np.asarray(reference["mo_coeff"]), np.asarray(sample["mo_coeff"])
        if left.shape != (ref_mol.nao_nr(), ref_mol.nao_nr()) or right.shape != left.shape:
            raise ValueError("Full square MO coefficient matrices are required.")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("MO coefficients must be finite.")
        cross = pyscf.gto.intor_cross("int1e_ovlp", ref_mol, mol)
        return left.conj().T @ cross @ right

    def run_algorithm(self, orbitals, max_iter=100):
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
        
        ncas = self.ncas
        nelec = self.nelec
        active_mos = self.active_mos
        pe_enabled = self.pe_enabled

        if not orbitals:
            raise ValueError("No orbital information provided.")

        if nelec % 2 != 0:
            raise ValueError("This implementation currently assumes an even number of active electrons.")

        if ncas <= 0 or nelec <= 0 or nelec > 2 * ncas:
            raise ValueError("Invalid ncas/nelec combination.")

        if max_iter < 1:
            raise ValueError("max_iter must be positive.")

        alg_type = self.alg_method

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

            snapshot = orbitals[k]

            if self.alg_method == "initial":
                # Always compare against geometry 0
                reference = orbitals[0]
                ref_set = set(initial_active.tolist())

            elif self.alg_method == "sequential":
                # Compare against the previous geometry
                reference = orbitals[k - 1]
                ref_set = set(reference_active)

            else:
                raise ValueError(
                    "alg_method must be 'initial' or 'sequential'."
                )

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

