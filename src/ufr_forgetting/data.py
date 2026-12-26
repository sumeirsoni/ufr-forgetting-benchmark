"""Fixed disjoint tuple splits and reproducible minibatch streams."""

import random

import torch


def make_splits(p, seed=1729, n_train=12_000, n_test=4_000):
    if p < 2 or p**4 < n_train + n_test:
        raise ValueError(f"p={p} cannot supply {n_train + n_test} unique tuples")
    ids = torch.tensor(random.Random(seed).sample(range(p**4), n_train + n_test))
    x1, y1, x2, y2 = ((ids // p**power) % p for power in (3, 2, 1, 0))
    tokens = torch.stack((x1, y1, x2, y2, torch.full_like(ids, p)), dim=1)
    labels = torch.stack(((x1 + y1) % p, (x2 - y2) % p, (x1 + 2 * y1) % p), dim=1)
    return (tokens[:n_train], labels[:n_train]), (tokens[n_train:], labels[n_train:])


def training_batches(split, batch_size, seed, start_step=0):
    """Shuffle each epoch and drop its short final batch."""
    generator = torch.Generator().manual_seed(seed)
    tokens, labels = split
    batches_per_epoch = len(tokens) // batch_size
    if batches_per_epoch == 0:
        raise ValueError("batch size exceeds the training split")
    epochs_to_skip, offset = divmod(start_step, batches_per_epoch)
    for _ in range(epochs_to_skip):
        torch.randperm(len(tokens), generator=generator)
    while True:
        indices = torch.randperm(len(tokens), generator=generator)[:batches_per_epoch * batch_size]
        for batch in indices.split(batch_size)[offset:]:
            yield tokens[batch], labels[batch]
        offset = 0
