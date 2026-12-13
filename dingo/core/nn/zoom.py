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
import math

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
    parameters live under 'zoom.'."""

    def __init__(self, flow, embedding_net, input_dim, context_dim,
                 hidden_dims=(512, 512), full_cov=True, aux_weight=1.0,
                 max_log_scale=12.0, detach_zoom=False):
        super().__init__(flow, embedding_net)
        self.zoom = ConditionalZoom(input_dim, context_dim, hidden_dims,
                                    full_cov, max_log_scale)
        self.aux_weight = aux_weight
        # detach_zoom: in training, the main (exact) NLL treats the zoom as a
        # fixed data-dependent bijection (no gradient to the zoom, and the zoom
        # does not send gradients into the embedding); the zoom is trained ONLY
        # by the auxiliary Gaussian term. The flow then minimizes the exact NLL
        # for whatever zoom it is given, so the posterior target is exact at
        # all times, and the zoom is not held back by the flow's fit.
        self.detach_zoom = detach_zoom

    def _context(self, *x):
        return self.embedding_net(*x) if self.embedding_net is not None else x[0]

    def _to_latent(self, y, c):
        mu, L, log_s = self.zoom.params(c)
        z = torch.linalg.solve_triangular(
            L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
        return z, log_s

    def log_prob(self, y, *x):
        c = self._context(*x)
        z, log_s = self._to_latent(y, c)
        return self.flow.log_prob(z, c) - log_s.sum(-1)

    def log_prob_and_aux(self, y, *x):
        """Main log-density and auxiliary Gaussian NLL of the zoom, one pass."""
        c = self._context(*x)
        if not self.detach_zoom:
            z, log_s = self._to_latent(y, c)
            log_q = self.flow.log_prob(z, c) - log_s.sum(-1)
            z_aux, log_s_aux = z, log_s
        else:
            mu, L, log_s_aux = self.zoom.params(c.detach())
            z_aux = torch.linalg.solve_triangular(
                L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
            z = torch.linalg.solve_triangular(
                L.detach(), (y - mu.detach()).unsqueeze(-1), upper=False).squeeze(-1)
            log_q = self.flow.log_prob(z, c) - log_s_aux.detach().sum(-1)
        aux_nll = (0.5 * (z_aux ** 2).sum(-1) + log_s_aux.sum(-1)
                   + 0.5 * z_aux.shape[-1] * math.log(2 * math.pi))
        return log_q, aux_nll

    def _from_latent(self, z, c):
        mu, L, log_s = self.zoom.params(c)
        y = mu.unsqueeze(1) + torch.einsum("bij,bnj->bni", L, z)
        return y, log_s

    def sample(self, *x, num_samples=1):
        c = self._context(*x)
        z = self.flow.sample(num_samples, c)                  # (B, N, D)
        y, _ = self._from_latent(z, c)
        return y

    def sample_and_log_prob(self, *x, num_samples=1):
        c = self._context(*x)
        z, log_qz = self.flow.sample_and_log_prob(num_samples, c)
        y, log_s = self._from_latent(z, c)
        return y, log_qz - log_s.sum(-1).unsqueeze(1)
