# Clean Phase 2 | p=29, MLP

| Method | Phase 1 grokking step (hits) | Final plasticity | Frozen head2 | Linear probe z2 | Phase 1 residual RankMe | Phase 1 layer 1 MLP RankMe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weight_decay | 2000 (3/3) | 100.0% | 4.7% | 5.5% | 52.2 | 161.3 |
| nuclear_norm | 2050 (2/3) | 100.0% | 8.4% | 13.0% | 49.4 | 130.5 |
| ufo | 2433 (3/3) | 100.0% | 3.9% | 4.0% | 46.5 | 124.8 |
| anna | 1833 (3/3) | 100.0% | 4.2% | 3.7% | 57.8 | 184.1 |
| anna_cov | 2000 (3/3) | 100.0% | 4.5% | 5.2% | 57.4 | 167.0 |
| sae_topk | 1800 (2/3) | 100.0% | 4.6% | 5.0% | 51.2 | 150.6 |

Accuracies and RankMe average all seeds. Grokking step averages the first step of each qualifying three-evaluation streak. The probe uses the frozen post-layer-norm readout features and trains for 300 steps on the Phase 1 training split.
