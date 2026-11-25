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
# Authors: Bryce Pickett <pickettosu@gmail.com>
#

import numpy as np
from pyscf import ao2mo, lib, lo
from pyscf.pbc import df as pbcdf
from pyscf.pbc import tools
from pyscf.pbc.scf import khf, krohf
from pyscf.pbc.tools import k2gamma


# Local orbitals of a k-point mean field, folded to a real-space lattice of nkpts cells
# ordered cell by cell with the reference cell first. Lattice matrices have the shape
# (nkpts*nlo, nkpts*nlo) and follow the LocalIntegrals interface, for the DMET driver
# with is_translation_invariant=True and the fragments of make_cell_fragments.
# Cluster integrals follow Cui, Zhu, Chan, JCTC 16, 119 (2020).
class KLocalIntegrals:

    def __init__(self, kmf, localization_type='meta_lowdin', ao2lo=None, imag_tol=1e-8):
        if localization_type not in ('meta_lowdin', 'lowdin', 'iao'):
            raise ValueError(
                f"Unknown localization_type='{localization_type}'. "
                f"Valid: 'meta_lowdin', 'lowdin', 'iao'")
        if (not isinstance(kmf, khf.KRHF) or isinstance(kmf, krohf.KROHF)
                or hasattr(kmf, 'xc')):
            raise NotImplementedError(
                "KLocalIntegrals takes a closed-shell KRHF mean field.")
        if not isinstance(kmf.with_df, (pbcdf.GDF, pbcdf.RSGDF)):
            raise NotImplementedError(
                "KLocalIntegrals needs Gaussian density fitting; use kmf.density_fit().")
        if kmf.cell.dimension == 2 and kmf.cell.low_dim_ft_type != 'inf_vacuum':
            raise NotImplementedError(
                "A 2D cell needs cell.low_dim_ft_type = 'inf_vacuum'.")

        self.mol = cell = kmf.cell
        self.mf = kmf
        self.imag_tol = imag_tol
        self.kpts = np.asarray(kmf.kpts)
        self.nkpts = len(self.kpts)
        self.kmesh = _gamma_centered_kmesh(cell, self.kpts)
        # phase[R, k] = exp(i R.k) / sqrt(nkpts), as in pyscf.pbc.tools.k2gamma.
        rvec = k2gamma.translation_vectors_for_kmesh(cell, self.kmesh)
        self.phase = np.exp(1j * rvec @ self.kpts.T) / np.sqrt(self.nkpts)

        ovlp = np.asarray(kmf.get_ovlp())
        hcore = np.asarray(kmf.get_hcore())
        dm = np.asarray(kmf.make_rdm1())
        fock = []
        for k in range(self.nkpts):
            sc = ovlp[k] @ kmf.mo_coeff[k]
            fock.append(sc @ np.diag(kmf.mo_energy[k]) @ sc.conj().T)
        fock = np.asarray(fock)
        # Ewald exchange term: removed from the Fock matrix and restored in the constant.
        self.madelung = 0.0
        if kmf.exxdiv is not None:
            if kmf.exxdiv != 'ewald':
                raise NotImplementedError(
                    "exxdiv='%s' is not supported; use exxdiv=None or 'ewald'." % kmf.exxdiv)
            self.madelung = tools.madelung(cell, self.kpts)
            for k in range(self.nkpts):
                sc = ovlp[k] @ kmf.mo_coeff[k][:, kmf.mo_occ[k] > 1.5]
                fock[k] += self.madelung * (sc @ sc.conj().T)

        if ao2lo is None:
            ao2lo = self._localize(kmf, ovlp, localization_type)
        self.ao2lo = np.asarray(ao2lo)
        self.nlo = self.ao2lo.shape[-1]
        ortho = max(abs(c.conj().T @ s @ c - np.eye(self.nlo)).max()
                    for c, s in zip(self.ao2lo, ovlp))
        if ortho >= 1e-8:
            raise RuntimeError("k-point local orbitals are not orthonormal (%.2e)." % ortho)

        self.norb = self.nkpts * self.nlo
        self.nelec = self.nkpts * cell.nelectron
        self.spin = 0
        self.active = np.ones((self.norb,), dtype=int)
        self.ti_ok = True
        self.e_hf = kmf.e_tot * self.nkpts
        self.max_memory = kmf.max_memory
        self.with_df = kmf.with_df
        self.cderi_ok = True

        self.active_oei = self._ao_to_lattice(hcore)
        self.active_fock = self._ao_to_lattice(fock)
        sc = np.einsum('kuv,kvi->kui', ovlp, self.ao2lo)
        self.ref_dm_loc = self._k_to_lattice(
            np.einsum('kui,kuv,kvj->kij', sc.conj(), dm, sc))
        self.active_const = (self.nkpts * kmf.energy_nuc()
                             - 0.5 * self.madelung * self.nelec)
        self._cluster = None

    @staticmethod
    def _localize(kmf, ovlp, localization_type):
        cell = kmf.cell
        if localization_type == 'lowdin':
            return np.asarray([lo.orth.lowdin(s) for s in ovlp])
        if localization_type == 'iao':
            return _iao_pao(kmf, ovlp)
        pre_orth_ao = lo.orth.restore_ao_character(cell, lo.orth.REF_BASIS)
        return np.asarray([lo.orth_ao(cell, 'meta_lowdin', pre_orth_ao=pre_orth_ao, s=s)
                           for s in ovlp])

    def _k_to_lattice(self, mat_k):
        # Sum_k phase[R,k] M_k phase[S,k]^*, a real (nkpts*n, nkpts*n) matrix.
        n = mat_k.shape[-1]
        lat = lib.einsum('Rk,kij,Sk->RiSj', self.phase, mat_k, self.phase.conj())
        imag = abs(lat.imag).max()
        if imag > self.imag_tol:
            raise RuntimeError(
                "Lattice matrix has an imaginary part of %.2e. The k-point local orbitals "
                "or the mean field break time-reversal symmetry; check that the mean field "
                "is converged (kmf.converged)." % imag)
        return lat.real.reshape(self.nkpts * n, self.nkpts * n)

    def _ao_to_lattice(self, mat_ao_k):
        return self._k_to_lattice(
            np.einsum('kui,kuv,kvj->kij', self.ao2lo.conj(), mat_ao_k, self.ao2lo))

    def _ao2emb(self, loc_2_dmet, num_active):
        # AO coefficients of the embedding orbitals at each k-point.
        c_r = loc_2_dmet[:, :num_active].reshape(self.nkpts, self.nlo, num_active)
        lo2emb = np.einsum('Rk,Rin->kin', self.phase.conj(), c_r)
        return np.einsum('kui,kin->kun', self.ao2lo, lo2emb)

    def _cluster_cderi(self, loc_2_dmet, num_active):
        # Real three-index cluster integrals B with (ij|kl) = sum_P B_P,ij B_P,kl.
        # For each auxiliary momentum q, L_q = nkpts^-1/2 sum C_ki^+ (L|ki kj) C_kj over
        # the pairs with ki - kj = q; B stacks the real and imaginary parts of all L_q.
        c = loc_2_dmet[:, :num_active]
        if (self._cluster is not None and self._cluster[0].shape == c.shape
                and np.array_equal(self._cluster[0], c)):
            return self._cluster[1]
        cell, kpts, nk = self.mol, self.kpts, self.nkpts
        nao = cell.nao_nr()
        coeff = self._ao2emb(loc_2_dmet, num_active)
        scaled = cell.get_scaled_kpts(kpts)

        def kpt_index(s):
            d = scaled - s
            d -= np.rint(d)
            return int(np.flatnonzero(abs(d).sum(axis=1) < 1e-6)[0])

        blocks = []
        for q in range(nk):
            lq = 0
            for i in range(nk):
                j = kpt_index(scaled[i] - scaled[q])
                rows = []
                for lpq_r, lpq_i, sign in self.with_df.sr_loop(
                        (kpts[i], kpts[j]), max_memory=self.max_memory, compact=False):
                    if sign != 1:
                        raise NotImplementedError(
                            "Negative-norm auxiliary blocks of a low-dimensional fit are "
                            "not supported.")
                    rows.append((lpq_r + 1j * lpq_i).reshape(-1, nao, nao))
                lpq = np.concatenate(rows)
                lq = lq + lib.einsum('um,Luv,vn->Lmn', coeff[i].conj(), lpq, coeff[j])
            lq = lib.pack_tril(lq) / np.sqrt(nk)
            blocks.extend((lq.real, lq.imag))
        cderi = np.ascontiguousarray(np.concatenate(blocks))
        self._cluster = (c.copy(), cderi)
        return cderi

    def const(self):
        return self.active_const

    def loc_oei(self):
        return self.active_oei

    def loc_fock(self, dm_loc=None):
        # Lattice Fock matrix h + J - K/2 of a translation-invariant lattice density,
        # with the Ewald exchange term removed.
        if dm_loc is None:
            return self.active_fock
        nk, nlo = self.nkpts, self.nlo
        blocks = lib.einsum('Rk,RiSj,Sl->kilj', self.phase.conj(),
                            dm_loc.reshape(nk, nlo, nk, nlo), self.phase)
        diag = np.arange(nk)
        dm_lo = blocks[diag, :, diag, :]
        off = blocks.copy()
        off[diag, :, diag, :] = 0.0
        if abs(off).max() > 1e-8:
            raise ValueError(
                "loc_fock needs a translation-invariant lattice density; the density "
                "couples k-points by %.2e." % abs(off).max())
        dm_ao = np.einsum('kui,kij,kvj->kuv', self.ao2lo, dm_lo, self.ao2lo.conj())
        if not np.any(dm_ao):
            return self.active_oei.copy()
        with lib.temporary_env(self.mf, exxdiv=None):
            veff = np.asarray(self.mf.get_veff(self.mol, dm_ao))
        return self.active_oei + self._ao_to_lattice(veff)

    def dmet_oei(self, loc_2_dmet, num_active):
        c = loc_2_dmet[:, :num_active]
        return c.T @ self.active_oei @ c

    def dmet_fock(self, loc_2_dmet, num_active, core_dm_loc, dm_loc=None):
        # Fock matrix of the lattice density dm_loc (default: the reference density)
        # projected onto the cluster, minus J - K/2 of its cluster part, which is the
        # Fock matrix of the core density.
        c = loc_2_dmet[:, :num_active]
        if dm_loc is None:
            dm_loc, fock = self.ref_dm_loc, self.active_fock
        else:
            fock = self.loc_fock(dm_loc)
        emb_dm = dm_loc - core_dm_loc
        gamma = c.T @ emb_dm @ c
        residual = abs(emb_dm - c @ gamma @ c.T).max()
        if residual > 1e-6:
            raise NotImplementedError(
                "KLocalIntegrals needs a core density equal to the environment part of an "
                "idempotent lattice density (no bath_1rdm); they differ by %.2e." % residual)
        b = lib.unpack_tril(self._cluster_cderi(loc_2_dmet, num_active))
        vj = np.einsum('Pij,Pkl,kl->ij', b, b, gamma)
        vk = np.einsum('Pik,Pjl,kl->ij', b, b, gamma)
        return c.T @ fock @ c - (vj - 0.5 * vk)

    def dmet_cderi(self, loc_2_dmet, num_active, with_df=None):
        if with_df is not None:
            raise NotImplementedError(
                "A separate perturbation-theory fit (auxbasis) is not supported for "
                "KLocalIntegrals.")
        return self._cluster_cderi(loc_2_dmet, num_active)

    def dmet_tei(self, loc_2_dmet, num_active):
        cderi = self._cluster_cderi(loc_2_dmet, num_active)
        return ao2mo.restore(8, cderi.T @ cderi, num_active)

    def dmet_init_guess_rhf(self, loc_2_dmet, num_active, num_pairs, nimp, chempot_imp):
        fock_emb = loc_2_dmet[:, :num_active].T @ self.active_fock @ loc_2_dmet[:, :num_active]
        if chempot_imp != 0.0:
            for orb in range(nimp):
                fock_emb[orb, orb] -= chempot_imp
        eigvals, eigvecs = np.linalg.eigh(fock_emb)
        eigvecs = eigvecs[:, eigvals.argsort()]
        return 2 * np.dot(eigvecs[:, :num_pairs], eigvecs[:, :num_pairs].T)

    def dmet_dip_mom(self, loc_2_dmet, num_active):
        return None

    def dmet_embedding_data(self, loc_2_dmet, num_active, core_1rdm_loc):
        raise NotImplementedError(
            "Spin-orbit coupling, NTOs and Dyson orbitals evaluate molecular integrals "
            "and are not available for a k-point mean field.")

    def dmet_embedded_ref(self, loc_2_dmet, num_active, ref_dm_ao):
        raise NotImplementedError(
            "embedded_ref_dm is not available for a k-point mean field.")


def _gamma_centered_kmesh(cell, kpts):
    # Mesh dimensions of a complete Gamma-centered k-point mesh.
    scaled = np.round(cell.get_scaled_kpts(kpts), 8) % 1.0
    kmesh = [len(np.unique(np.round(scaled[:, i], 8) % 1.0)) for i in range(3)]
    complete = np.prod(kmesh) == len(kpts) and all(
        np.allclose(np.sort(np.unique(np.round(scaled[:, i], 8) % 1.0)),
                    np.arange(n) / n, atol=1e-6) for i, n in enumerate(kmesh))
    if not complete:
        raise ValueError(
            "kpts must be a complete Gamma-centered mesh, e.g. cell.make_kpts(kmesh).")
    return kmesh


def _iao_pao(kmf, ovlp):
    # IAOs at each k-point, then the AOs outside the minimal basis projected out of the
    # IAO space; each set Lowdin-orthogonalized (Cui, Zhu, Chan, appendix A).
    from pyscf.lo import iao
    from prism.dmet.iao_helper import construct_p_list
    cell = kmf.cell
    minao = 'gth-szv-molopt-sr' if cell.pseudo else 'minao'
    occ = [c[:, o > 0] for c, o in zip(kmf.mo_coeff, kmf.mo_occ)]
    c_iao = iao.iao(cell, occ, minao=minao, kpts=kmf.kpts)
    p_list = construct_p_list(cell, iao.reference_mol(cell, minao))
    ao2lo = []
    for k, s in enumerate(ovlp):
        c = lo.orth.vec_lowdin(c_iao[k], s)
        if np.any(p_list == 0):
            pao = np.eye(len(s))[:, p_list == 0] - c @ (c.conj().T @ s[:, p_list == 0])
            c = np.hstack((c, lo.orth.vec_lowdin(pao, s)))
        ao2lo.append(c)
    return np.asarray(ao2lo)


def make_cell_fragments(k_ints):
    # One fragment per cell of the lattice, the reference cell first.
    frags = []
    for cell_idx in range(k_ints.nkpts):
        mask = np.zeros((k_ints.norb,), dtype=int)
        mask[cell_idx * k_ints.nlo:(cell_idx + 1) * k_ints.nlo] = 1
        frags.append(mask)
    return frags
