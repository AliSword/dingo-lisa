"""
Per-event "zoom" for the Dingo normalizing flow.

A data-dependent affine change of variables is applied to the (standardized)
parameters BEFORE the neural spline flow:

    z = L(c)^{-1} (y - mu(c)),        c = embedding_net(data)

with L(c) lower-triangular and positive diagonal (log-diagonal s(c)). The flow
then models z, which is O(1) at every SNR, instead of a posterior that becomes
~1e-3 of the prior scale at high SNR. The density stays exact:

    log q(y | d) = log q_flow(z | c) - sum_i s_i(c)

Initialization: the output layer of the zoom head is zero, so mu = 0, L = I,
and the model is IDENTICAL to the network it was loaded from.

Optional auxiliary term (aux_weight > 0): -log N(y; mu, L L^T). With an
infinitely flexible flow the main term is minimized by q = p for ANY invertible
zoom, so the auxiliary term only selects WHICH zoom (the Gaussian fit of the
posterior); the target posterior is unchanged. It helps the zoom learn to
centre and scale instead of leaving that work to the splines.
"""
import copy
import math
import os

import torch
import torch.nn as nn

from dingo.core.nn.nsf import FlowWrapper


class ConditionalZoom(nn.Module):
    def __init__(self, input_dim, context_dim, hidden_dims=(512, 512),
                 full_cov=True, max_log_scale=12.0):
        super().__init__()
        self.input_dim = input_dim
        self.full_cov = full_cov
        self.max_log_scale = max_log_scale
        layers, d = [], context_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.body = nn.Sequential(*layers)
        n_off = input_dim * (input_dim - 1) // 2 if full_cov else 0
        self.head = nn.Linear(d, 2 * input_dim + n_off)
        nn.init.zeros_(self.head.weight)        # identity at initialization
        nn.init.zeros_(self.head.bias)
        rows, cols = torch.tril_indices(input_dim, input_dim, offset=-1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

    def params(self, context):
        """Returns mu (B, D), L (B, D, D) lower-triangular, log_s (B, D)."""
        D = self.input_dim
        out = self.head(self.body(context))
        mu = out[..., :D]
        log_s = out[..., D:2 * D].clamp(-self.max_log_scale, self.max_log_scale)
        L = torch.diag_embed(torch.exp(log_s))
        if self.full_cov:
            off = torch.zeros_like(L)
            off[:, self.rows, self.cols] = out[..., 2 * D:]
            L = L + off
        return mu, L, log_s


class ZoomFlowWrapper(FlowWrapper):
    """FlowWrapper with a conditional affine zoom in front of the flow.
    State-dict keys of the original FlowWrapper are unchanged; the new
    parameters live under 'zoom.' (and 'zoom_embedding.' for a fixed zoom)."""

    def __init__(self, flow, embedding_net, input_dim, context_dim,
                 hidden_dims=(512, 512), full_cov=True, aux_weight=1.0,
                 max_log_scale=12.0, detach_zoom=False, fixed_zoom_path=None,
                 context_from_zoom=False):
        super().__init__(flow, embedding_net)
        self.zoom = ConditionalZoom(input_dim, context_dim, hidden_dims,
                                    full_cov, max_log_scale)
        self.aux_weight = aux_weight
        # detach_zoom: in training, the main (exact) NLL treats the zoom as a
        # fixed data-dependent bijection (no gradient to the zoom, and the zoom
        # does not send gradients into the embedding); the zoom is trained ONLY
        # by the auxiliary Gaussian term.
        self.detach_zoom = detach_zoom
        # fixed_zoom_path: the zoom is a FROZEN, pre-trained network with its
        # own frozen embedding (a copy of a previously trained model's
        # embedding), loaded from this file. It never changes during training,
        # so the flow learns a stationary problem; the NLL stays exact. If the
        # file is missing (e.g. at inference on another machine) the weights
        # come from the model checkpoint's state dict.
        self.fixed = fixed_zoom_path is not None
        # context_from_zoom (fixed zoom only): the flow is ALSO conditioned on
        # the zoom's own estimate (mu, log s, off-diagonal of L), so it can learn
        # corrections relative to the zoom as a function of what the zoom saw.
        # The flow must then be built with context_dim + zoom_feature_dim
        # (done in nsf.create_nsf_with_rb_projection_embedding_net).
        self.context_from_zoom = context_from_zoom
        assert not context_from_zoom or self.fixed, "context_from_zoom needs a fixed zoom"
        if self.fixed:
            self.zoom_embedding = copy.deepcopy(embedding_net)
            if os.path.exists(fixed_zoom_path):
                d = torch.load(fixed_zoom_path, map_location="cpu", weights_only=False)
                self.zoom_embedding.load_state_dict(d["embedding_state_dict"])
                self.zoom.load_state_dict(d["state_dict"])
            else:
                print(f"fixed zoom file {fixed_zoom_path} not found: zoom weights "
                      f"must come from the checkpoint state dict")
            for p in list(self.zoom.parameters()) + list(self.zoom_embedding.parameters()):
                p.requires_grad_(False)
            self.zoom.eval()
            self.zoom_embedding.eval()

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "fixed", False):        # frozen zoom: always eval mode
            self.zoom.eval()
            self.zoom_embedding.eval()
        return self

    def _context(self, *x):
        return self.embedding_net(*x) if self.embedding_net is not None else x[0]

    @staticmethod
    def zoom_feature_dim(input_dim, full_cov=True):
        return 2 * input_dim + (input_dim * (input_dim - 1) // 2 if full_cov else 0)

    def _zoom_params(self, c, x):
        if self.fixed:
            with torch.no_grad():
                return self.zoom.params(self.zoom_embedding(*x))
        return self.zoom.params(c)

    def _flow_context(self, c, mu, L, log_s):
        if not self.context_from_zoom:
            return c
        feats = [mu, log_s]
        if self.zoom.full_cov:
            feats.append(L[:, self.zoom.rows, self.zoom.cols])
        return torch.cat([c] + [f.detach() for f in feats], dim=-1)

    def _latent_and_context(self, y, *x):
        c = self._context(*x)
        mu, L, log_s = self._zoom_params(c, x)
        z = torch.linalg.solve_triangular(
            L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
        return z, log_s, self._flow_context(c, mu, L, log_s)

    def _to_latent(self, y, c, x):          # kept for the diagnostic scripts
        mu, L, log_s = self._zoom_params(c, x)
        z = torch.linalg.solve_triangular(
            L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
        return z, log_s

    def log_prob(self, y, *x):
        z, log_s, fc = self._latent_and_context(y, *x)
        return self.flow.log_prob(z, fc) - log_s.sum(-1)

    def log_prob_and_aux(self, y, *x):
        """Main log-density and auxiliary Gaussian NLL of the zoom, one pass."""
        if self.fixed or not self.detach_zoom:
            z, log_s, fc = self._latent_and_context(y, *x)
            log_q = self.flow.log_prob(z, fc) - log_s.sum(-1)
            z_aux, log_s_aux = z, log_s
        else:
            c = self._context(*x)
            mu, L, log_s_aux = self.zoom.params(c.detach())
            z_aux = torch.linalg.solve_triangular(
                L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
            z = torch.linalg.solve_triangular(
                L.detach(), (y - mu.detach()).unsqueeze(-1), upper=False).squeeze(-1)
            log_q = self.flow.log_prob(z, c) - log_s_aux.detach().sum(-1)
        aux_nll = (0.5 * (z_aux ** 2).sum(-1) + log_s_aux.sum(-1)
                   + 0.5 * z_aux.shape[-1] * math.log(2 * math.pi))
        return log_q, aux_nll

    def _sample_setup(self, *x):
        c = self._context(*x)
        mu, L, log_s = self._zoom_params(c, x)
        return mu, L, log_s, self._flow_context(c, mu, L, log_s)

    def sample(self, *x, num_samples=1):
        mu, L, _, fc = self._sample_setup(*x)
        z = self.flow.sample(num_samples, fc)                 # (B, N, D)
        return mu.unsqueeze(1) + torch.einsum("bij,bnj->bni", L, z)

    def sample_and_log_prob(self, *x, num_samples=1):
        mu, L, log_s, fc = self._sample_setup(*x)
        z, log_qz = self.flow.sample_and_log_prob(num_samples, fc)
        y = mu.unsqueeze(1) + torch.einsum("bij,bnj->bni", L, z)
        return y, log_qz - log_s.sum(-1).unsqueeze(1)
