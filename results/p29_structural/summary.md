# Structural factoring comparison | p=29, MLP

| Method | Phase 1 grokking step (hits) | Final plasticity | Frozen head2 | Linear probe z2 | Phase 1 trunk gradient cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| weight_decay | 2000 (3/3) | 100.0% | 4.7% | 5.5% | +0.0601 |
| nuclear_norm | 2050 (2/3) | 100.0% | 8.4% | 13.0% | -0.0981 |
| ufo | 2433 (3/3) | 100.0% | 3.9% | 4.0% | -0.3844 |
| anna | 1833 (3/3) | 100.0% | 4.2% | 3.7% | +0.2437 |
| sae_topk | 1800 (2/3) | 100.0% | 4.6% | 5.0% | -0.2149 |
| sep_embed | 967 (3/3) | 100.0% | 3.7% | 4.1% | -0.1033 |
| split_mlp | 2250 (2/3) | 100.0% | 3.5% | 3.4% | +0.0055 |
| l1_sparse | 2500 (1/3) | 100.0% | 3.4% | 3.5% | +0.1952 |
| full_factored | 467 (3/3) | 100.0% | 100.0% | 100.0% | +0.0000 |

Accuracy and cosine average all seeds. Grokking step averages the first step of each qualifying three-evaluation streak. The dense rows come from the saved clean Phase 2 comparison. The CSVs in this directory contain the four new conditions.
