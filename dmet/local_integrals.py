# Copyright 2026 Prism Developers. All Rights Reserved.
# Adapted from QC-DMET (Copyright 2015 Sebastian Wouters)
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
# Authors: Bryce Pickett <pickettosu@gmail.com>
#

import numpy as np
from pyscf import ao2mo, lib, lo
from pyscf.ao2mo import _ao2mo
from pyscf.lo import nao, orth
from pyscf.tools import molden

from prism.dmet import iao_helper


class LocalIntegrals:

    def __init__(self, mf, active_orbs=None, localization_type='meta_lowdin',
                 ao_rotation=None, localization_threshold=1e-6):
        if localization_type not in ('meta_lowdin', 'boys', 'lowdin', 'iao'):
            raise ValueError(
                f"Unknown localization_type='{localization_type}'. "
                f"Valid: 'meta_lowdin', 'boys', 'lowdin', 'iao'")
        if active_orbs is None:
            active_orbs = list(range(mf.mol.nao_nr()))

        self.mol = mf.mol
        self.mf = mf
        self.e_hf = mf.e_tot
        # A pyscf.pbc Cell at the Gamma point; its integrals include the periodic images.
        self.periodic = getattr(self.mol, 'pbc_intor', None) is not None
        if self.periodic:
            _check_gamma_point(mf)
        _dm = mf.make_rdm1()
        _hcore = mf.get_hcore()
        if self.periodic:
            self.ovlp = np.asarray(mf.get_ovlp())
        else:
            self.ovlp = self.mol.intor_symmetric('int1e_ovlp')
        # ROHF is spin-resolved in the density but keeps one set of orbitals, so the
        # density and the Fock build are selected on different quantities.
        self.full_dm_ao = _dm[0] + _dm[1] if _dm.ndim == 3 else _dm
        # 2S of the reference, which sets the occupations of the bath density.
        self.spin = (int(np.rint(np.einsum('ij,ji->', _dm[0] - _dm[1], self.ovlp)))
                     if _dm.ndim == 3 else 0)
        if np.asarray(mf.mo_coeff).ndim == 3:  # UHF/UKS
            # F = S C eps C.T S: rotation-invariant, avoids BLAS noise in get_veff.
            SC_a = np.dot(self.ovlp, mf.mo_coeff[0])
            SC_b = np.dot(self.ovlp, mf.mo_coeff[1])
            fock_a = SC_a @ np.diag(mf.mo_energy[0]) @ SC_a.T
            fock_b = SC_b @ np.diag(mf.mo_energy[1]) @ SC_b.T
            self.full_fock_ao = 0.5 * (fock_a + fock_b)
        else:  # RHF/ROHF/RKS
            SC = np.dot(self.ovlp, mf.mo_coeff)
            self.full_fock_ao = SC @ np.diag(mf.mo_energy) @ SC.T
        # Ewald exchange term of a periodic mean field: removed from the Fock matrix and
        # restored in the constant, so the embedding uses the bare density-fitted ERIs.
        self.madelung = _ewald_exxdiv_madelung(mf) if self.periodic else 0.0
        if self.madelung != 0.0:
            self.full_fock_ao = self.full_fock_ao + self.madelung * _exxdiv_fock_shift(mf, self.ovlp)
        self.full_jk_ao = self.full_fock_ao - _hcore

        self._which = localization_type
        self.active = np.zeros((self.mol.nao_nr(),), dtype=int)
        self.active[active_orbs] = 1
        self.norb = np.sum(self.active)
        _mo_occ = mf.mo_occ
        _frozen_mask = self.active == 0
        if _mo_occ.ndim == 2:  # UHF: sum frozen electrons from both spin channels
            if np.any(_frozen_mask):
                raise NotImplementedError(
                    "Frozen-core UHF references are not supported. "
                    "Pass active_orbs=list(range(mol.nao_nr()))."
                )
            _frozen_elec = 0.0
        else:
            _frozen_elec = np.sum(_mo_occ[_frozen_mask])
        self.nelec = int(np.rint(self.mol.nelectron - _frozen_elec))

        if self._which in ('meta_lowdin', 'boys'):
            if self._which == 'meta_lowdin':
                if self.norb != self.mol.nao_nr():
                    raise ValueError(
                        "Invalid active_orbs for meta_lowdin: this localization "
                        "requires the full active space.")
            if self._which == 'boys':
                if mf.mo_coeff.ndim == 3:
                    raise NotImplementedError(
                        "Boys localization requires a single set of spatial orbitals. "
                        "Use 'meta_lowdin' or 'iao' for UHF references."
                    )
                if self.periodic:
                    raise NotImplementedError(
                        "Boys localization needs the position operator, which is not "
                        "periodic. Use 'meta_lowdin', 'lowdin' or 'iao' for a Cell.")
                self.ao2loc = mf.mo_coeff[:, self.active == 1]
            if self.norb == self.mol.nao_nr():
                # Be (Z=4) needs an explicit valence shell for meta_lowdin to span the minimal
                # basis; touch the global table only for Be and restore it after.
                has_be = 4 in self.mol.atom_charges()
                if has_be:
                    _aoshell_be_saved = nao.AOSHELL[4]
                    nao.AOSHELL[4] = ['1s0p0d0f', '2s1p0d0f']
                try:
                    self.ao2loc = orth.orth_ao(self.mol, 'meta_lowdin')
                finally:
                    if has_be:
                        nao.AOSHELL[4] = _aoshell_be_saved
                if ao_rotation is not None:
                    self.ao2loc = np.dot(self.ao2loc, ao_rotation.T)
            if self._which == 'boys':
                loc = lo.Boys(self.mol, self.ao2loc)
                loc.conv_tol = localization_threshold
                self.ao2loc = loc.kernel()
            self.ti_ok = False
        if self._which == 'lowdin':
            if self.norb != self.mol.nao_nr():
                raise ValueError(
                    "Invalid active_orbs for lowdin: this localization "
                    "requires the full active space.")
            ovlp_eigs, ovlp_vecs = np.linalg.eigh(self.ovlp)
            self.ao2loc = ovlp_vecs @ np.diag(np.power(ovlp_eigs, -0.5)) @ ovlp_vecs.T
            self.ti_ok = False
        if self._which == 'iao':
            if self.norb != self.mol.nao_nr():
                raise ValueError(
                    "Invalid active_orbs for iao: this localization "
                    "requires the full active space.")
            # ao2loc is BLAS-order sensitive for near-degenerate HOMO/LUMO; pin num_threads.
            self.ao2loc = iao_helper.localize_iao(self.mol, mf)
            if ao_rotation is not None:
                self.ao2loc = np.dot(self.ao2loc, ao_rotation.T)
            self.ti_ok = False
        if self.loc_ortho() >= 1e-8:
            raise RuntimeError("LMO basis is not orthonormal")

        if _mo_occ.ndim == 2:
            self.frozen_dm_ao = np.zeros_like(self.full_dm_ao)
            self.frozen_jk_ao = np.zeros_like(self.full_jk_ao)
        else:
            self.frozen_dm_mo = _mo_occ.copy()
            self.frozen_dm_mo[self.active == 1] = 0
            self.frozen_dm_ao = mf.mo_coeff @ np.diag(self.frozen_dm_mo) @ mf.mo_coeff.T
            _v_frozen = self._get_veff(self.frozen_dm_ao)
            self.frozen_jk_ao = _v_frozen[0] if _v_frozen.ndim == 3 else _v_frozen
        self.frozen_oei_ao = self.full_fock_ao - self.full_jk_ao + self.frozen_jk_ao

        self.active_const = mf.energy_nuc() + np.einsum(
            'ij,ij->', self.frozen_oei_ao - 0.5 * self.frozen_jk_ao, self.frozen_dm_ao)
        # Ewald exchange energy, -m/2 per electron.
        self.active_const -= 0.5 * self.madelung * self.mol.nelectron
        self.active_oei = self.ao2loc.T @ self.frozen_oei_ao @ self.ao2loc
        self.active_fock = self.ao2loc.T @ self.full_fock_ao @ self.ao2loc
        # Two-electron integrals, cheapest source first. Only a density-fitted mean field
        # carries with_df, and it builds its tensor on demand, so dmet_tei uses it there.
        self.with_df = getattr(mf, 'with_df', None)
        # Three-index cluster integrals need a Gaussian fit; a plane-wave fit gives
        # cluster integrals through dmet_tei only.
        self.cderi_ok = self.with_df is not None and (
            not self.periodic or _is_gdf(self.with_df))
        # Memory budget handed to the embedded solvers.
        self.max_memory = getattr(mf, 'max_memory', None)
        self.eri_in_mem = False
        self.active_eri = None
        if self.with_df is None and self.norb <= 150:
            if getattr(mf, '_eri', None) is not None:
                # Reuse the AO integrals the mean field already holds.
                self.active_eri = ao2mo.incore.full(mf._eri, self.ao2loc, compact=False)
            else:
                self.active_eri = ao2mo.outcore.full_iofree(
                    self.mol, self.ao2loc, compact=False)
            self.active_eri = self.active_eri.reshape(
                self.norb, self.norb, self.norb, self.norb)
            self.eri_in_mem = True

    def _get_veff(self, dm_ao):
        # J - K/2 of an AO density; without the Ewald exchange term for a periodic mean field.
        if self.periodic:
            if not np.any(dm_ao):
                return np.zeros_like(dm_ao)
            with lib.temporary_env(self.mf, exxdiv=None):
                return self.mf.get_veff(self.mol, dm_ao)
        return self.mf.get_veff(self.mol, dm_ao)

    def molden(self, filename):
        with open(filename, 'w') as the_file:
            molden.header(self.mol, the_file)
            molden.orbital_coeff(self.mol, the_file, self.ao2loc)

    def loc_ortho(self):
        # Largest deviation from orthonormality over the orbital pairs.
        return np.abs(self.ao2loc.T @ self.ovlp @ self.ao2loc
                      - np.eye(self.norb)).max()

    def const(self):
        return self.active_const

    def loc_oei(self):
        return self.active_oei

    def loc_fock(self, dm_loc=None):
        if dm_loc is None:
            return self.active_fock
        if not self.eri_in_mem:
            dm_ao = self.ao2loc @ dm_loc @ self.ao2loc.T
            _v_ao = self._get_veff(dm_ao)
            jk_ao = _v_ao[0] if _v_ao.ndim == 3 else _v_ao
            jk_loc = self.ao2loc.T @ jk_ao @ self.ao2loc
        else:
            jk_loc = (np.einsum('ijkl,ij->kl', self.active_eri, dm_loc)
                      - 0.5 * np.einsum('ijkl,ik->jl', self.active_eri, dm_loc))
        return self.active_oei + jk_loc

    def loc_tei(self):
        if self.with_df is not None:
            raise RuntimeError(
                "Integrals over all localized orbitals are not built for a density-fitted "
                "mean field; only cluster integrals are, through dmet_tei.")
        if not self.eri_in_mem:
            raise RuntimeError("ERIs are not stored in memory.")
        return self.active_eri

    def dmet_oei(self, loc_2_dmet, num_active):
        return loc_2_dmet[:, :num_active].T @ self.active_oei @ loc_2_dmet[:, :num_active]

    def dmet_fock(self, loc_2_dmet, num_active, core_dm_loc, dm_loc=None):
        return loc_2_dmet[:, :num_active].T @ self.loc_fock(core_dm_loc) @ loc_2_dmet[:, :num_active]

    def dmet_dip_mom(self, loc_2_dmet, num_active):
        # Dipole integrals over the molecule, in the embedded basis; None for a Cell.
        if self.periodic:
            return None
        transfo = self.ao2loc @ loc_2_dmet[:, :num_active]
        dip_mom_ao = self.mol.intor_symmetric('int1e_r', comp=3)
        dip_mom_emb = np.zeros((dip_mom_ao.shape[0], num_active, num_active))
        for d in range(dip_mom_ao.shape[0]):
            dip_mom_emb[d] = transfo.T @ dip_mom_ao[d] @ transfo
        return dip_mom_emb

    def dmet_embedding_data(self, loc_2_dmet, num_active, core_1rdm_loc):
        # Molecule, embedded orbitals and frozen density, for Prism code that
        # works in the AO basis.
        if self.periodic:
            raise NotImplementedError(
                "Spin-orbit coupling, NTOs and Dyson orbitals evaluate molecular integrals "
                "and are not available for a periodic Cell.")
        ao2emb = self.ao2loc @ loc_2_dmet[:, :num_active]
        core_dm_ao = self.ao2loc @ core_1rdm_loc @ self.ao2loc.T
        return {'mol': self.mol, 'ao2emb': ao2emb, 'core_dm_ao': core_dm_ao}

    def dmet_embedded_ref(self, loc_2_dmet, num_active, ref_dm_ao):
        # Reference density in the embedded basis, for use in place of the embedded SCF.
        sc = self.ovlp @ (self.ao2loc @ loc_2_dmet[:, :num_active])
        return sc.T @ ref_dm_ao @ sc

    def dmet_init_guess_rhf(self, loc_2_dmet, num_active, num_pairs, nimp, chempot_imp):
        fock_emb = loc_2_dmet[:, :num_active].T @ self.active_fock @ loc_2_dmet[:, :num_active]
        if chempot_imp != 0.0:
            for orb in range(nimp):
                fock_emb[orb, orb] -= chempot_imp
        eigvals, eigvecs = np.linalg.eigh(fock_emb)
        eigvecs = eigvecs[:, eigvals.argsort()]
        return 2 * np.dot(eigvecs[:, :num_pairs], eigvecs[:, :num_pairs].T)

    def dmet_cderi(self, loc_2_dmet, num_active, with_df=None):
        # Three-index cluster integrals, naux x npair against npair^2/2 for dmet_tei.
        # Filled one auxiliary block at a time.
        if with_df is None:
            with_df = self.with_df
        if with_df is None:
            raise RuntimeError(
                "dmet_cderi needs a density-fitted mean field; none carries with_df.")
        ao2emb = np.dot(self.ao2loc, loc_2_dmet[:, :num_active])
        mosym, _, moij, ijslice = ao2mo.incore._conc_mos(ao2emb, ao2emb, compact=True)
        npair = num_active * (num_active + 1) // 2
        cderi = np.empty((with_df.get_naoaux(), npair))
        p1 = 0
        for eri in with_df.loop():
            p0, p1 = p1, p1 + eri.shape[0]
            _ao2mo.nr_e2(eri, moij, ijslice, aosym='s2', mosym=mosym, out=cderi[p0:p1])
        return cderi

    def dmet_tei(self, loc_2_dmet, num_active):
        # Eightfold-packed, which is what the solvers hand to mf._eri. The full
        # (n,n,n,n) form is eight times larger; solvers that need it unpack with
        # ao2mo.restore(1, ...) for the contraction that needs it.
        if self.with_df is not None:
            # Cluster integrals from the three-index tensor, so the AO integrals are
            # never rebuilt. They carry the fitting error of the mean field.
            ao2emb = np.dot(self.ao2loc, loc_2_dmet[:, :num_active])
            return ao2mo.restore(8, self.with_df.ao2mo(ao2emb, compact=True), num_active)
        if not self.eri_in_mem:
            transfo = np.dot(self.ao2loc, loc_2_dmet[:, :num_active])
            if getattr(self.mf, '_eri', None) is not None:
                return ao2mo.restore(
                    8, ao2mo.incore.full(self.mf._eri, transfo, compact=True), num_active)
            return ao2mo.restore(
                8, ao2mo.outcore.full_iofree(self.mol, transfo, compact=True), num_active)
        return ao2mo.restore(8, ao2mo.incore.full(
            ao2mo.restore(8, self.active_eri, self.norb), loc_2_dmet[:, :num_active],
            compact=True), num_active)


def _check_gamma_point(mf):
    from pyscf.pbc.scf import khf
    if isinstance(mf, khf.KSCF):
        raise ValueError(
            "LocalIntegrals takes a Gamma-point mean field; use KLocalIntegrals for a "
            "k-point mean field.")
    kpt = getattr(mf, 'kpt', np.zeros(3))
    if np.linalg.norm(kpt) > 1e-12:
        raise ValueError(
            "LocalIntegrals takes a Gamma-point mean field; mf.kpt is %s." % kpt)


def _ewald_exxdiv_madelung(mf):
    # Madelung constant of the Ewald exchange correction carried by mf, or 0.
    exxdiv = getattr(mf, 'exxdiv', None)
    if not isinstance(exxdiv, str) or exxdiv.lower() != 'ewald':
        if exxdiv is not None:
            raise NotImplementedError(
                "exxdiv='%s' is not supported; use exxdiv=None or 'ewald'." % exxdiv)
        return 0.0
    if hasattr(mf, 'xc'):
        from pyscf.dft import libxc
        if not libxc.is_hybrid_xc(mf.xc):
            return 0.0
        raise NotImplementedError(
            "A hybrid functional with exxdiv='ewald' is not supported; set "
            "mf.exxdiv = None and rerun the mean field.")
    from pyscf.pbc import tools
    return tools.madelung(mf.mol, np.zeros((1, 3)))


def _exxdiv_fock_shift(mf, ovlp):
    # S P S, with P the projector the Ewald term shifts by -m: doubly occupied orbitals
    # in full, singly occupied ones by half (the ROHF effective Fock averages the spins).
    mo_occ = np.asarray(mf.mo_occ)
    if mo_occ.ndim == 2:  # UHF: spin-averaged, as the Fock matrix is
        shift = 0
        for c, occ in zip(mf.mo_coeff, mo_occ):
            sc = ovlp @ c[:, occ > 0.5]
            shift = shift + 0.5 * (sc @ sc.T)
        return shift
    sc_d = ovlp @ mf.mo_coeff[:, mo_occ > 1.5]
    sc_s = ovlp @ mf.mo_coeff[:, (mo_occ > 0.5) & (mo_occ < 1.5)]
    return sc_d @ sc_d.T + 0.5 * (sc_s @ sc_s.T)


def _is_gdf(with_df):
    from pyscf.pbc import df as pbcdf
    if not isinstance(with_df, (pbcdf.GDF, pbcdf.RSGDF)):
        return False
    cell = with_df.cell
    return cell.dimension != 2 or getattr(cell, 'low_dim_ft_type', None) == 'inf_vacuum'
