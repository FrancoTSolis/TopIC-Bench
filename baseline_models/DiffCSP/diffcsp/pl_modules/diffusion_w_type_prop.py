# TopoConnect addition (not part of upstream DiffCSP).
# Property-conditioned ab-initio generation with composable classifier-free
# guidance, mirroring the MatterGen adapter scheme used in the TopoConnect
# benchmark: per-property embeddings added to the time embedding, learned null
# embeddings with independent per-field conditioning dropout, and a guided
# sampler that composes the unconditional score with the two single-property
# marginals. Zero-initialised output layers make the conditional model start
# exactly at the (2nd-pretrained) unconditional prior.
#
# STATUS: written against the repo interfaces; smoke-test before long runs.
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from diffcsp.pl_modules.diffusion_w_type import (
    MAX_ATOMIC_NUM,
    CSPDiffusion,
)

# (mean, std) over the TopoConnect stage-3 labels inside the physical window
# (E_coh in [-15, 0] eV/atom, rho0*lambda <= 1e-10 Ohm m^2; n = 1,734).
DEFAULT_PROP_STATS = {
    "e_coh": (-5.7703, 2.1401),
    "log_rho0_lambda": (-14.3449, 0.8046),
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
        # learned embedding used when the field is dropped / unlabelled
        self.null = nn.Parameter(torch.zeros(time_dim))

    def forward(self, value_std, use_cond_mask):
        """value_std: (B,) standardised scalar; use_cond_mask: (B,) bool."""
        emb = self.net(value_std[:, None])
        return torch.where(use_cond_mask[:, None], emb,
                           self.null[None, :].expand_as(emb))


class CSPDiffusionProp(CSPDiffusion):
    """CSPDiffusion + two-property conditioning and composable guidance.

    Extra hparams (see conf/model/diffusion_w_type_prop.yaml):
      cond_dropout: independent per-field dropout probability (default 0.2)
      prop_stats:   {prop_name: [mean, std]} for standardisation
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cond_dropout = float(getattr(self.hparams, "cond_dropout", 0.2))
        stats = getattr(self.hparams, "prop_stats", None) or DEFAULT_PROP_STATS
        self.prop_stats = {k: tuple(v) for k, v in dict(stats).items()}
        self.prop_embs = nn.ModuleDict(
            {p: PropertyEmbedding(self.time_dim) for p in PROPS}
        )

    # ---------- helpers ----------
    def _standardise(self, name, value):
        mean, std = self.prop_stats[name]
        return (value - mean) / std

    def _batch_labels(self, batch):
        """Read raw labels attached by CrystDatasetProp; NaN = unlabelled."""
        out = {}
        for p in PROPS:
            v = getattr(batch, p, None)
            if v is None:
                v = torch.full((batch.num_graphs,), float("nan"),
                               device=self.device)
            out[p] = v.float().view(-1)
        return out

    def _cond_time_emb(self, time_emb, labels, cond_mask):
        """time_emb (B,D) + sum_p emb_p; labels raw, cond_mask {p: (B,) bool}."""
        out = time_emb
        for p in PROPS:
            raw = labels[p]
            ok = cond_mask[p] & torch.isfinite(raw)
            std = self._standardise(p, torch.nan_to_num(raw, nan=0.0))
            out = out + self.prop_embs[p](std, ok)
        return out

    # ---------- training ----------
    def forward(self, batch):
        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        labels = self._batch_labels(batch)
        # independent per-field conditioning dropout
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

        from diffcsp.common.data_utils import lattice_params_to_matrix_torch
        from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        rand_l, rand_x = torch.randn_like(lattices), torch.randn_like(frac_coords)
        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.

        gt_atom_types_onehot = F.one_hot(
            batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM).float()
        rand_t = torch.randn_like(gt_atom_types_onehot)
        atom_type_probs = (
            c0.repeat_interleave(batch.num_atoms)[:, None] * gt_atom_types_onehot
            + c1.repeat_interleave(batch.num_atoms)[:, None] * rand_t)

        pred_l, pred_x, pred_t = self.decoder(
            time_emb, atom_type_probs, input_frac_coords, input_lattice,
            batch.num_atoms, batch.batch)

        tar_x = d_log_p_wrapped_normal(
            sigmas_per_atom * rand_x, sigmas_per_atom) / torch.sqrt(sigmas_norm_per_atom)

        loss_lattice = F.mse_loss(pred_l, rand_l)
        loss_coord = F.mse_loss(pred_x, tar_x)
        loss_type = F.mse_loss(pred_t, rand_t)
        loss = (self.hparams.cost_lattice * loss_lattice
                + self.hparams.cost_coord * loss_coord
                + self.hparams.cost_type * loss_type)
        return {"loss": loss, "loss_lattice": loss_lattice,
                "loss_coord": loss_coord, "loss_type": loss_type}

    # ---------- composable guided sampling ----------
    @torch.no_grad()
    def sample_guided(self, batch, target_e_coh, target_log_rho,
                      gamma_e=1.0, gamma_rho=1.0, step_lr=1e-5):
        """Ancestral sampling with composable classifier-free guidance.

        Per denoising step the decoder is evaluated three times (unconditional,
        E_coh-only, rho-only) and each predicted score/noise channel is composed
        as  s + gamma_e*(s_E - s) + gamma_rho*(s_rho - s).
        """
        batch_size = batch.num_graphs
        dev = self.device
        labels = {
            "e_coh": torch.full((batch_size,), float(target_e_coh), device=dev),
            "log_rho0_lambda": torch.full((batch_size,), float(target_log_rho),
                                          device=dev),
        }
        masks = {
            "uncond": {p: torch.zeros(batch_size, dtype=torch.bool, device=dev)
                       for p in PROPS},
            "e_only": {"e_coh": torch.ones(batch_size, dtype=torch.bool, device=dev),
                       "log_rho0_lambda": torch.zeros(batch_size, dtype=torch.bool,
                                                      device=dev)},
            "r_only": {"e_coh": torch.zeros(batch_size, dtype=torch.bool, device=dev),
                       "log_rho0_lambda": torch.ones(batch_size, dtype=torch.bool,
                                                     device=dev)},
        }

        def guided_decoder(time_emb, t_t, x_t, l_t):
            preds = {}
            for key, m in masks.items():
                emb = self._cond_time_emb(time_emb, labels, m)
                preds[key] = self.decoder(emb, t_t, x_t, l_t,
                                          batch.num_atoms, batch.batch)
            out = []
            for i in range(3):   # pred_l, pred_x, pred_t
                u, e, r = preds["uncond"][i], preds["e_only"][i], preds["r_only"][i]
                out.append(u + gamma_e * (e - u) + gamma_rho * (r - u))
            return out

        l_T = torch.randn([batch_size, 3, 3], device=dev)
        x_T = torch.rand([batch.num_nodes, 3], device=dev)
        t_T = torch.randn([batch.num_nodes, MAX_ATOMIC_NUM], device=dev)

        traj = {self.beta_scheduler.timesteps: {
            "num_atoms": batch.num_atoms, "atom_types": t_T,
            "frac_coords": x_T % 1., "lattices": l_T}}

        for t in tqdm(range(self.beta_scheduler.timesteps, 0, -1)):
            times = torch.full((batch_size,), t, device=dev)
            time_emb = self.time_embedding(times)

            alphas = self.beta_scheduler.alphas[t]
            alphas_cumprod = self.beta_scheduler.alphas_cumprod[t]
            sigmas = self.beta_scheduler.sigmas[t]
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]
            c0 = 1.0 / torch.sqrt(alphas)
            c1 = (1 - alphas) / torch.sqrt(1 - alphas_cumprod)

            x_t = traj[t]["frac_coords"]
            l_t = traj[t]["lattices"]
            t_t = traj[t]["atom_types"]

            # corrector
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            step_size = step_lr * (sigma_x / self.sigma_scheduler.sigma_begin) ** 2
            std_x = torch.sqrt(2 * step_size)
            _, pred_x, _ = guided_decoder(time_emb, t_t, x_t, l_t)
            pred_x = pred_x * torch.sqrt(sigma_norm)
            x_t_minus_05 = x_t - step_size * pred_x + std_x * rand_x

            # predictor
            rand_l = torch.randn_like(l_T) if t > 1 else torch.zeros_like(l_T)
            rand_t = torch.randn_like(t_T) if t > 1 else torch.zeros_like(t_T)
            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            adjacent_sigma_x = self.sigma_scheduler.sigmas[t - 1]
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))

            pred_l, pred_x, pred_t = guided_decoder(
                time_emb, t_t, x_t_minus_05, l_t)
            pred_x = pred_x * torch.sqrt(sigma_norm)

            traj[t - 1] = {
                "num_atoms": batch.num_atoms,
                "atom_types": c0 * (t_t - c1 * pred_t) + sigmas * rand_t,
                "frac_coords": (x_t_minus_05 - step_size * pred_x + std_x * rand_x) % 1.,
                "lattices": c0 * (l_t - c1 * pred_l) + sigmas * rand_l,
            }

        traj_stack = {
            "num_atoms": batch.num_atoms,
            "atom_types": torch.stack(
                [traj[i]["atom_types"] for i in
                 range(self.beta_scheduler.timesteps, -1, -1)]).argmax(dim=-1) + 1,
            "all_frac_coords": torch.stack(
                [traj[i]["frac_coords"] for i in
                 range(self.beta_scheduler.timesteps, -1, -1)]),
            "all_lattices": torch.stack(
                [traj[i]["lattices"] for i in
                 range(self.beta_scheduler.timesteps, -1, -1)]),
        }
        return traj[0], traj_stack
