# TopoConnect addition (not part of upstream DiffCSP++).
# Property-conditioned, space-group-constrained ab-initio generation with
# composable classifier-free guidance. Mirrors the DiffCSP variant
# (diffcsp/pl_modules/diffusion_w_type_prop.py in the DiffCSP clone): per-
# property embeddings added to the time embedding, learned null embeddings with
# independent per-field conditioning dropout, and a guided sampler that composes
# the unconditional score with the two single-property marginals. The
# space-group / Wyckoff machinery of DiffCSP++ is orthogonal to conditioning and
# is reused verbatim from the base CSPDiffusion.
#
# STATUS: written against the repo interfaces; smoke-test before long runs.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter
from tqdm import tqdm

from diffcsp.common.data_utils import lattice_params_to_matrix_torch
from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal
from diffcsp.pl_modules.diffusion_w_type import CSPDiffusion, MAX_ATOMIC_NUM

# (mean, std) over the TopoConnect stage-3 train labels inside the physical
# window (E_coh in [-15, 0] eV/atom, 0 < rho0*lambda <= 1e-10 Ohm m^2;
# n = 3,516 after the rho0*lambda backfill; recomputed 2026-07-28).
DEFAULT_PROP_STATS = {
    "e_coh": (-5.7616, 2.0453),
    "log_rho0_lambda": (-14.3358, 0.8218),
}
PROPS = ("e_coh", "log_rho0_lambda")


class PropertyEmbedding(nn.Module):
    """Scalar property -> time_dim vector, zero-initialised output layer."""

    def __init__(self, time_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, time_dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.null = nn.Parameter(torch.zeros(time_dim))

    def forward(self, value_std, use_cond_mask):
        emb = self.net(value_std[:, None])
        return torch.where(use_cond_mask[:, None], emb,
                           self.null[None, :].expand_as(emb))


class CSPDiffusionProp(CSPDiffusion):
    """DiffCSP++ CSPDiffusion + two-property conditioning + composable guidance."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cond_dropout = float(getattr(self.hparams, "cond_dropout", 0.2))
        stats = getattr(self.hparams, "prop_stats", None) or DEFAULT_PROP_STATS
        self.prop_stats = {k: tuple(v) for k, v in dict(stats).items()}
        self.prop_embs = nn.ModuleDict(
            {p: PropertyEmbedding(self.time_dim) for p in PROPS}
        )

    # ---------- conditioning helpers ----------
    def _standardise(self, name, value):
        mean, std = self.prop_stats[name]
        return (value - mean) / std

    def _batch_labels(self, batch):
        out = {}
        for p in PROPS:
            v = getattr(batch, p, None)
            if v is None:
                v = torch.full((batch.num_graphs,), float("nan"), device=self.device)
            out[p] = v.float().view(-1)
        return out

    def _cond_time_emb(self, time_emb, labels, cond_mask):
        out = time_emb
        for p in PROPS:
            raw = labels[p]
            ok = cond_mask[p] & torch.isfinite(raw)
            std = self._standardise(p, torch.nan_to_num(raw, nan=0.0))
            out = out + self.prop_embs[p](std, ok)
        return out

    # ---------- training ----------
    def forward(self, batch, batch_idx=None):
        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        # inject property conditioning with independent per-field dropout
        labels = self._batch_labels(batch)
        cond_mask = {
            p: torch.rand(batch_size, device=self.device) > self.cond_dropout
            for p in PROPS
        }
        time_emb = self._cond_time_emb(time_emb, labels, cond_mask)

        alphas_cumprod = self.beta_scheduler.alphas_cumprod[times]
        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1. - alphas_cumprod)

        sigmas = self.sigma_scheduler.sigmas[times]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        lattices = self.crystal_family.de_so3(lattices)
        frac_coords = batch.frac_coords

        rand_x = torch.randn_like(frac_coords)
        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]

        rand_x_anchor = rand_x[batch.anchor_index]
        rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
        rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        ori_crys_fam = self.crystal_family.m2v(lattices)
        ori_crys_fam = self.crystal_family.proj_k_to_spacegroup(ori_crys_fam, batch.spacegroup)
        rand_crys_fam = torch.randn_like(ori_crys_fam)
        rand_crys_fam = self.crystal_family.proj_k_to_spacegroup(rand_crys_fam, batch.spacegroup)
        input_crys_fam = c0[:, None] * ori_crys_fam + c1[:, None] * rand_crys_fam
        input_crys_fam = self.crystal_family.proj_k_to_spacegroup(input_crys_fam, batch.spacegroup)

        gt_atom_types_onehot = F.one_hot(batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM).float()
        rand_t = torch.randn_like(gt_atom_types_onehot)[batch.anchor_index]
        atom_type_probs = (c0.repeat_interleave(batch.num_atoms)[:, None] * gt_atom_types_onehot
                           + c1.repeat_interleave(batch.num_atoms)[:, None] * rand_t)
        atom_type_probs = atom_type_probs[batch.anchor_index]

        pred_crys_fam, pred_x, pred_t = self.decoder(
            time_emb, atom_type_probs, input_frac_coords, input_crys_fam,
            batch.num_atoms, batch.batch)
        pred_crys_fam = self.crystal_family.proj_k_to_spacegroup(pred_crys_fam, batch.spacegroup)

        pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)
        tar_x_anchor = d_log_p_wrapped_normal(
            sigmas_per_atom * rand_x_anchor, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        loss_lattice = F.mse_loss(pred_crys_fam, rand_crys_fam)
        loss_coord = F.mse_loss(pred_x_proj, tar_x_anchor)
        loss_type = F.mse_loss(pred_t, rand_t)
        loss = (self.hparams.cost_lattice * loss_lattice
                + self.hparams.cost_coord * loss_coord
                + self.hparams.cost_type * loss_type)
        return {'loss': loss, 'loss_lattice': loss_lattice,
                'loss_coord': loss_coord, 'loss_type': loss_type}

    # ---------- composable guided sampling ----------
    @torch.no_grad()
    def sample_guided(self, batch, target_e_coh, target_log_rho,
                      gamma_e=1.0, gamma_rho=1.0, step_lr=1e-5):
        batch_size = batch.num_graphs
        dev = self.device
        labels = {
            "e_coh": torch.full((batch_size,), float(target_e_coh), device=dev),
            "log_rho0_lambda": torch.full((batch_size,), float(target_log_rho), device=dev),
        }
        masks = {
            "uncond": {p: torch.zeros(batch_size, dtype=torch.bool, device=dev) for p in PROPS},
            "e_only": {"e_coh": torch.ones(batch_size, dtype=torch.bool, device=dev),
                       "log_rho0_lambda": torch.zeros(batch_size, dtype=torch.bool, device=dev)},
            "r_only": {"e_coh": torch.zeros(batch_size, dtype=torch.bool, device=dev),
                       "log_rho0_lambda": torch.ones(batch_size, dtype=torch.bool, device=dev)},
        }

        def guided_decode(time_emb, t_t, x_t, crys_fam_t):
            preds = {}
            for key, m in masks.items():
                emb = self._cond_time_emb(time_emb, labels, m)
                preds[key] = self.decoder(emb, t_t, x_t, crys_fam_t,
                                          batch.num_atoms, batch.batch)
            out = []
            for i in range(3):   # pred_crys_fam, pred_x, pred_t
                u, e, r = preds["uncond"][i], preds["e_only"][i], preds["r_only"][i]
                out.append(u + gamma_e * (e - u) + gamma_rho * (r - u))
            return out

        x_T = torch.rand([batch.num_nodes, 3]).to(dev)
        crys_fam_T = torch.randn([batch_size, 6]).to(dev)
        crys_fam_T = self.crystal_family.proj_k_to_spacegroup(crys_fam_T, batch.spacegroup)
        t_T = torch.randn([batch.num_nodes, MAX_ATOMIC_NUM]).to(dev)

        time_start = self.beta_scheduler.timesteps - 1
        l_T = self.crystal_family.v2m(crys_fam_T)
        x_T_all = torch.cat([x_T[batch.anchor_index],
                             torch.ones(batch.ops.size(0), 1).to(dev)], dim=-1).unsqueeze(-1)
        x_T = (batch.ops @ x_T_all).squeeze(-1)[:, :3] % 1.
        t_T = t_T[batch.anchor_index]

        traj = {time_start: {
            'num_atoms': batch.num_atoms, 'atom_types': t_T,
            'frac_coords': x_T % 1., 'lattices': l_T, 'crys_fam': crys_fam_T}}

        for t in tqdm(range(time_start, 0, -1)):
            times = torch.full((batch_size,), t, device=dev)
            time_emb = self.time_embedding(times)

            alphas = self.beta_scheduler.alphas[t]
            alphas_cumprod = self.beta_scheduler.alphas_cumprod[t]
            sigmas = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]
            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']
            crys_fam_t = traj[t]['crys_fam']
            t_t = traj[t]['atom_types']

            # Corrector
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            step_size = step_lr / (sigma_norm * (self.sigma_scheduler.sigma_begin) ** 2)
            std_x = torch.sqrt(2 * step_size)
            rand_x_anchor = rand_x[batch.anchor_index]
            rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
            rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)

            pred_crys_fam, pred_x, pred_t = guided_decode(time_emb, t_t, x_t, crys_fam_t)
            pred_x = pred_x * torch.sqrt(sigma_norm)
            pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)
            pred_x_anchor = scatter(pred_x_proj, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]
            pred_x = (batch.ops[:, :3, :3] @ pred_x_anchor.unsqueeze(-1)).squeeze(-1)
            x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x
            crys_fam_t_minus_05 = crys_fam_t
            frac_coords_all = torch.cat([x_t_minus_05[batch.anchor_index],
                                         torch.ones(batch.ops.size(0), 1).to(dev)], dim=-1).unsqueeze(-1)
            x_t_minus_05 = (batch.ops @ frac_coords_all).squeeze(-1)[:, :3] % 1.
            t_t_minus_05 = t_t

            # Predictor
            rand_crys_fam = torch.randn_like(crys_fam_T)
            rand_crys_fam = self.crystal_family.proj_k_to_spacegroup(rand_crys_fam, batch.spacegroup)
            ori_crys_fam = crys_fam_t_minus_05
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            adjacent_sigma_x = self.sigma_scheduler.sigmas[t - 1]
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))
            rand_x_anchor = rand_x[batch.anchor_index]
            rand_x_anchor = (batch.ops_inv[batch.anchor_index] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
            rand_x = (batch.ops[:, :3, :3] @ rand_x_anchor.unsqueeze(-1)).squeeze(-1)
            rand_t = rand_t[batch.anchor_index]

            pred_crys_fam, pred_x, pred_t = guided_decode(time_emb, t_t_minus_05, x_t_minus_05, crys_fam_t_minus_05)
            pred_x = pred_x * torch.sqrt(sigma_norm)
            crys_fam_t_minus_1 = c0 * (ori_crys_fam - c1 * pred_crys_fam) + sigmas * rand_crys_fam
            crys_fam_t_minus_1 = self.crystal_family.proj_k_to_spacegroup(crys_fam_t_minus_1, batch.spacegroup)
            pred_x_proj = torch.einsum('bij, bj-> bi', batch.ops_inv, pred_x)
            pred_x_anchor = scatter(pred_x_proj, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]
            pred_x = (batch.ops[:, :3, :3] @ pred_x_anchor.unsqueeze(-1)).squeeze(-1)
            pred_t = scatter(pred_t, batch.anchor_index, dim=0, reduce='mean')[batch.anchor_index]

            x_t_minus_1 = x_t_minus_05 - step_size * pred_x + std_x * rand_x
            l_t_minus_1 = self.crystal_family.v2m(crys_fam_t_minus_1)
            frac_coords_all = torch.cat([x_t_minus_1[batch.anchor_index],
                                         torch.ones(batch.ops.size(0), 1).to(dev)], dim=-1).unsqueeze(-1)
            x_t_minus_1 = (batch.ops @ frac_coords_all).squeeze(-1)[:, :3] % 1.
            t_t_minus_1 = c0 * (t_t_minus_05 - c1 * pred_t) + sigmas * rand_t
            t_t_minus_1 = t_t_minus_1[batch.anchor_index]

            traj[t - 1] = {
                'num_atoms': batch.num_atoms, 'atom_types': t_t_minus_1,
                'frac_coords': x_t_minus_1 % 1., 'lattices': l_t_minus_1,
                'crys_fam': crys_fam_t_minus_1}

        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': torch.stack([traj[i]['atom_types'] for i in range(time_start, -1, -1)]).argmax(dim=-1) + 1,
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in range(time_start, -1, -1)]),
            'all_lattices': torch.stack([traj[i]['lattices'] for i in range(time_start, -1, -1)]),
        }
        from copy import deepcopy as dc
        res = dc(traj[0])
        res['atom_types'] = res['atom_types'].argmax(dim=-1) + 1
        return res, traj_stack
