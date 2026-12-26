"""Held-out accuracy, gradient interference, RankMe, and unit selectivity."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import training_batches


@torch.no_grad()
def evaluate(model, test, batch_size, shifted, collect=False, include_loss=False):
    model.eval()
    correct = torch.zeros(2, dtype=torch.long, device=test[0].device)
    total_loss = torch.zeros((), device=test[0].device) if include_loss else None
    features = []
    for x, y in zip(*(part.split(batch_size) for part in test)):
        logits1, logits2, acts = model(x)
        labels1 = y[:, 2 if shifted else 0]
        correct += torch.stack(((logits1.argmax(1) == labels1).sum(),
                                (logits2.argmax(1) == y[:, 1]).sum()))
        if include_loss:
            total_loss += F.cross_entropy(logits1, labels1, reduction="sum")
        if collect:
            features.append([h.cpu() for h in (acts.residual, *acts.mlp_acts)])
    accuracy = dict(zip(("acc_z1", "acc_z2"), (correct.cpu().double() / len(test[0])).tolist()))
    if include_loss:
        accuracy["test_loss_z1"] = total_loss.item() / len(test[0])
    return accuracy, [torch.cat(layer) for layer in zip(*features)]


@torch.enable_grad()
def gradient_interference(model, test, shifted):
    model.eval()
    parameters = tuple(model.trunk_parameters())
    cosines = []
    for x, y in zip(*(part.tensor_split(10) for part in test)):
        logits1, logits2, _ = model(x)
        grads1 = torch.autograd.grad(F.cross_entropy(logits1, y[:, 2 if shifted else 0]),
                                     parameters, retain_graph=True)
        grads2 = torch.autograd.grad(F.cross_entropy(logits2, y[:, 1]), parameters)
        flat1 = torch.cat([g.reshape(-1) for g in grads1])
        flat2 = torch.cat([g.reshape(-1) for g in grads2])
        cosines.append(F.cosine_similarity(flat1, flat2, dim=0))
    return torch.stack(cosines).mean().item()


def effective_rank(h):
    h = h.double()
    singular = torch.linalg.svdvals(h - h.mean(dim=0))
    if singular.sum() == 0:
        return 0.0
    proportions = singular / singular.sum()
    return (-(proportions * proportions.clamp_min(1e-12).log()).sum()).exp().item()


@torch.no_grad()
def probe_split(model, split, batch_size):
    tokens, labels = split
    features = [model.final_norm(model.encode(batch).residual) for batch in tokens.split(batch_size)]
    return torch.cat(features), labels[:, 1]


def probe_factor2(model, train, test, batch_size, p, seed):
    model.eval().requires_grad_(False)
    train_features = probe_split(model, train, batch_size)
    test_features = probe_split(model, test, batch_size)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20_000 + seed)
        probe = nn.Linear(train_features[0].size(1), p)
    probe.to(train_features[0].device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=0)
    batches = training_batches(train_features, batch_size, 30_000 + seed)
    for _ in range(300):
        features, labels = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(probe(features), labels)
        loss.backward()
        optimizer.step()
    if not all(parameter.isfinite().all().item() for parameter in probe.parameters()):
        raise FloatingPointError("Non-finite Factor 2 probe parameters")
    with torch.no_grad():
        def accuracy(split):
            features, labels = split
            return (probe(features).argmax(dim=1) == labels).float().mean().item()

        return {"probe_acc_z2": accuracy(test_features), "probe_train_acc_z2": accuracy(train_features)}


def anova(h, labels, p):
    centered = h.double() - h.double().mean(dim=0)
    groups = F.one_hot(labels, p).T.to(centered.dtype)
    counts = groups.sum(dim=1)
    present = int((counts > 0).sum())
    between = ((groups @ centered).square() / counts[:, None].clamp_min(1)).sum(dim=0)
    total = centered.square().sum(dim=0)
    within = (total - between).clamp_min(0)
    score = (between / (present - 1)) / (within / (len(h) - present)).clamp_min(1e-24)
    eta2 = between / total.clamp_min(1e-24)
    return score, eta2


def unit_selectivity(h, labels1, labels2, p, threshold):
    f1, eta1 = anova(h, labels1, p)
    f2, eta2 = anova(h, labels2, p)
    # The eta-squared cutoff is equivalent to an F-score cutoff for fixed degrees of freedom.
    z1, z2 = eta1 >= threshold, eta2 >= threshold
    fractions = {
        "single_factor": (z1 ^ z2).double().mean().item(),
        "polysemantic": (z1 & z2).double().mean().item(),
        "unselective": (~(z1 | z2)).double().mean().item(),
        "z1_only": (z1 & ~z2).double().mean().item(),
        "z2_only": (z2 & ~z1).double().mean().item(),
    }
    units = [{"f_z1": a, "f_z2": b, "eta2_z1": c, "eta2_z2": d}
             for a, b, c, d in zip(f1.tolist(), f2.tolist(), eta1.tolist(), eta2.tolist())]
    return fractions, units


def measure(model, test, batch_size, shifted, p, threshold):
    accuracy, features = evaluate(model, test, batch_size, shifted, collect=True)
    labels = test[1].cpu()
    selectivity, units = unit_selectivity(features[-1], labels[:, 2 if shifted else 0],
                                          labels[:, 1], p, threshold)
    metrics = {
        **accuracy,
        "gradient_cosine": gradient_interference(model, test, shifted),
        **{f"rank_{name}": effective_rank(h)
           for name, h in zip(("residual", "mlp0", "mlp1"), features)},
        **selectivity,
    }
    return metrics, units
