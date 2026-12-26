"""Two-layer causal pre-norm Transformer with EQ-position probes."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SEQ_LEN = 5
D_MODEL = 128
N_HEADS = 4
D_MLP = 512
N_LAYERS = 2
HALF = D_MODEL // 2
STRUCTURAL_METHODS = ("sep_embed", "split_mlp", "l1_sparse", "full_factored")


@dataclass
class Activations:
    residual: Tensor
    mlp_acts: list[Tensor]
    attn_weights: list[Tensor]

    def for_target(self, target):
        return self.mlp_acts if target == "mlp" else self.attn_weights


class Block(nn.Module):
    def __init__(self, width=D_MODEL, heads=N_HEADS, mlp_width=D_MLP, split_mlp=False):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.split_mlp = split_mlp
        if split_mlp:
            self.mlp_norm = SplitNorm()
            self.mlp_in = nn.ModuleList(nn.Linear(HALF, D_MLP // 2) for _ in range(2))
            self.mlp_out = nn.ModuleList(nn.Linear(D_MLP // 2, HALF) for _ in range(2))
        else:
            self.mlp_norm = nn.LayerNorm(width)
            self.mlp_in = nn.Linear(width, mlp_width)
            self.mlp_out = nn.Linear(mlp_width, width)
        self.register_buffer("causal_mask", torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool).triu(1))

    def forward(self, x, eq_only=False):
        batch, length, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(batch, length, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        if eq_only:
            q = q[:, :, -1:]
            x = x[:, -1:]
        scores = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        if not eq_only:
            scores = scores.masked_fill(self.causal_mask, -torch.inf)
        weights = scores.softmax(dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, q.size(-2), width)
        x = x + self.attn_out(attended)
        normed = self.mlp_norm(x)
        if self.split_mlp:
            hidden_halves = [F.gelu(layer(part)) for layer, part in zip(self.mlp_in, normed.split(HALF, dim=-1))]
            hidden = torch.cat(hidden_halves, dim=-1)
            update = torch.cat([layer(part) for layer, part in zip(self.mlp_out, hidden_halves)], dim=-1)
        else:
            hidden = F.gelu(self.mlp_in(normed))
            update = self.mlp_out(hidden)
        return x + update, hidden[:, -1], weights[:, :, -1].flatten(1)


class SplitNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.LayerNorm(HALF)
        self.right = nn.LayerNorm(HALF)

    def forward(self, x):
        left, right = x.split(HALF, dim=-1)
        return torch.cat((self.left(left), self.right(right)), dim=-1)


def position_embedding(width):
    position = nn.Parameter(torch.empty(SEQ_LEN, width))
    return nn.init.normal_(position, std=0.2)


def encode_blocks(x, blocks):
    mlp, attn = [], []
    for index, block in enumerate(blocks):
        # At the final layer only EQ is read out. All keys and values still participate.
        x, hidden, weights = block(x, eq_only=index == N_LAYERS - 1)
        mlp.append(hidden)
        attn.append(weights)
    return Activations(x[:, -1], mlp, attn)


class FactorStream(nn.Module):
    def __init__(self, p, start):
        super().__init__()
        self.start = start
        self.embedding = nn.Embedding(p, HALF)
        self.emb_eq = nn.Embedding(1, HALF)
        self.position = position_embedding(HALF)
        self.blocks = nn.ModuleList(Block(HALF, N_HEADS // 2, D_MLP // 2) for _ in range(N_LAYERS))

    def forward(self, tokens):
        pair = self.embedding(tokens[:, self.start:self.start + 2])
        operands = F.pad(pair, (0, 0, self.start, 2 - self.start))
        eq = self.emb_eq.weight.expand(len(tokens), 1, HALF)
        return encode_blocks(torch.cat((operands, eq), dim=1) + self.position, self.blocks)


class DualRuleTransformer(nn.Module):
    def __init__(self, p, method=None):
        super().__init__()
        self.method = method
        self.split_heads = method in ("split_mlp", "full_factored")
        if method == "full_factored":
            self.factor1 = FactorStream(p, start=0)
            self.factor2 = FactorStream(p, start=2)
        else:
            if method == "sep_embed":
                self.emb1 = nn.Embedding(p, D_MODEL)
                self.emb2 = nn.Embedding(p, D_MODEL)
                self.emb_eq = nn.Embedding(1, D_MODEL)
            else:
                self.embedding = nn.Embedding(p + 1, D_MODEL)
            self.position = position_embedding(D_MODEL)
            self.blocks = nn.ModuleList(Block(split_mlp=method == "split_mlp") for _ in range(N_LAYERS))
        self.final_norm = SplitNorm() if self.split_heads else nn.LayerNorm(D_MODEL)
        head_width = HALF if self.split_heads else D_MODEL
        self.head1 = nn.Linear(head_width, p)
        self.head2 = nn.Linear(head_width, p)

    def encode(self, tokens):
        if self.method == "full_factored":
            left, right = self.factor1(tokens), self.factor2(tokens)
            return Activations(torch.cat((left.residual, right.residual), dim=-1),
                               [torch.cat(parts, dim=-1) for parts in zip(left.mlp_acts, right.mlp_acts)],
                               [torch.cat(parts, dim=-1) for parts in zip(left.attn_weights, right.attn_weights)])
        if self.method == "sep_embed":
            x = torch.cat((self.emb1(tokens[:, :2]), self.emb2(tokens[:, 2:4]),
                           self.emb_eq.weight.expand(len(tokens), 1, D_MODEL)), dim=1)
        else:
            x = self.embedding(tokens)
        return encode_blocks(x + self.position, self.blocks)

    def shifted_logits(self, activations):
        h = self.final_norm(activations.residual)
        return self.head1(h[:, :HALF] if self.split_heads else h)

    def forward(self, tokens):
        acts = self.encode(tokens)
        h = self.final_norm(acts.residual)
        left, right = h.split(HALF, dim=-1) if self.split_heads else (h, h)
        return self.head1(left), self.head2(right), acts

    def trunk_parameters(self):
        for name, parameter in self.named_parameters():
            if not name.startswith(("head1.", "head2.")):
                yield parameter

    def factor2_trunk_parameters(self):
        yield from self.factor2.parameters()
        yield from self.final_norm.right.parameters()

    def trunk_linear_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name not in ("head1", "head2"):
                yield module.weight
