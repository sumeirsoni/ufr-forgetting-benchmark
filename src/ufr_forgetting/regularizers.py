"""Layer-wise objectives, each reduced by the mean across layers."""

import torch
from torch import nn
from torch.nn import functional as F

from .models import D_MLP, N_HEADS, N_LAYERS, SEQ_LEN, STRUCTURAL_METHODS


DENSE_METHODS = ("sgd_baseline", "weight_decay", "nuclear_norm", "ufo", "anna", "anna_cov", "sae_topk")
METHODS = DENSE_METHODS + STRUCTURAL_METHODS
REGULARIZED = DENSE_METHODS[2:]
K_SCHEDULE = {"mlp": (511, 32), "attn": (384, 5)}
EPS = 1e-6


def batch_normalize(h):
    variance, mean = torch.var_mean(h, dim=0, correction=0)
    # Clamp only the square root's input so constant features have finite backward derivatives.
    std = variance.clamp_min(torch.finfo(h.dtype).tiny).sqrt()
    return (h - mean) / (std + EPS)


def neighbor_count(k, batch_size):
    return min(k, batch_size - 1)


def anna_loss(h, k):
    k = neighbor_count(k, len(h))
    if k == 0:
        return h.sum() * 0
    z = F.normalize(batch_normalize(h), dim=1, eps=EPS)
    squared_norms = z.square().sum(dim=1)
    if k == len(h) - 1:
        # Sum all directed off-diagonal distances without constructing the pair matrix.
        return 2 * (len(h) * squared_norms.sum() - z.sum(dim=0).square().sum()) / (len(h) * k)
    distances = squared_norms[:, None] + squared_norms[None, :] - 2 * (z @ z.T)
    distances.fill_diagonal_(torch.inf)
    return distances.topk(k, dim=1, largest=False, sorted=False).values.mean()


def covariance_loss(h):
    if len(h) < 2:
        return h.sum() * 0
    centered = h - h.mean(dim=0)
    covariance = centered.T @ centered / (len(h) - 1)
    diagonal_mask = torch.eye(h.size(1), device=h.device, dtype=torch.bool)
    return covariance.masked_fill(diagonal_mask, 0).square().sum() / h.size(1)


def nuclear_loss(h):
    # MPS lacks SVD. A differentiable device copy keeps the exact SVD gradient.
    source = h.cpu() if h.device.type == "mps" else h
    value = torch.linalg.svdvals(source).sum() / (h.size(0) * h.size(1)**0.5)
    return value.to(h.device)


class TopKSparseAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = 32
        self.encoder = nn.Linear(D_MLP, 2 * D_MLP)
        self.decoder = nn.Linear(2 * D_MLP, D_MLP)
        nn.init.zeros_(self.decoder.bias)
        self.project_decoder()

    def encode(self, h):
        positive = self.encoder(h - self.decoder.bias).relu()
        values, indices = positive.topk(self.k, dim=1, sorted=False)
        return torch.zeros_like(positive).scatter(1, indices, values)

    def forward(self, h):
        return self.decoder(self.encode(h))

    @torch.no_grad()
    def project_decoder(self):
        weight = self.decoder.weight
        weight.copy_(F.normalize(weight, dim=0))


class RepresentationLoss(nn.Module):
    def __init__(self, method, target, lambda_cov):
        super().__init__()
        self.method = method
        self.schedule = K_SCHEDULE[target]
        self.lambda_cov = lambda_cov
        self.autoencoders = nn.ModuleList()
        if method == "ufo":
            width = D_MLP if target == "mlp" else N_HEADS * SEQ_LEN
            self.autoencoders.extend(
                nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, width))
                for _ in range(N_LAYERS)
            )
        elif method == "sae_topk":
            if target != "mlp":
                raise ValueError("sae_topk requires --target mlp")
            self.autoencoders.extend(TopKSparseAutoencoder() for _ in range(N_LAYERS))

    def after_step(self):
        if self.method == "sae_topk":
            for autoencoder in self.autoencoders:
                autoencoder.project_decoder()

    def forward(self, activations):
        losses = []
        for layer, h in enumerate(activations):
            h = h.float()
            if self.method == "nuclear_norm":
                loss = nuclear_loss(h)
            elif self.method in ("ufo", "sae_topk"):
                h = batch_normalize(h)
                loss = F.mse_loss(self.autoencoders[layer](h), h)
            else:
                loss = anna_loss(h, self.schedule[layer])
                if self.method == "anna_cov":
                    loss = loss + self.lambda_cov * covariance_loss(h)
            losses.append(loss)
        return torch.stack(losses).mean()
