# MLP sweep

| Method | Phase 2 reg | Grokking step (hits) | Phase 1 z2 | Plasticity | Retention | Trunk grad cosine | Residual RankMe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sgd_baseline | off | n/a (0/3) | 4.6 ± 1.3% | 97.5 ± 1.0% | 2.1 ± 0.1% | -0.003 ± 0.005 | 109.6 ± 1.6 |
| weight_decay | off | n/a (0/3) | 5.3 ± 0.6% | 98.0 ± 0.6% | 2.2 ± 0.5% | 0.002 ± 0.001 | 108.6 ± 2.3 |
| nuclear_norm | off | n/a (0/3) | 6.9 ± 2.8% | 98.7 ± 0.3% | 2.0 ± 0.0% | -0.012 ± 0.006 | 108.4 ± 4.1 |
| nuclear_norm | on | n/a (0/3) | 6.9 ± 2.8% | 98.7 ± 0.2% | 2.0 ± 0.3% | -0.015 ± 0.002 | 108.2 ± 4.2 |
| ufo | off | n/a (0/3) | 8.4 ± 4.3% | 98.8 ± 0.4% | 2.3 ± 0.6% | 0.002 ± 0.010 | 107.1 ± 0.5 |
| ufo | on | n/a (0/3) | 8.4 ± 4.3% | 98.9 ± 0.4% | 2.2 ± 0.4% | 0.015 ± 0.007 | 104.9 ± 0.3 |
| anna | off | n/a (0/3) | 4.8 ± 2.0% | 93.5 ± 8.2% | 1.8 ± 0.4% | -0.004 ± 0.024 | 97.2 ± 13.9 |
| anna | on | n/a (0/3) | 4.8 ± 2.0% | 80.7 ± 29.7% | 2.0 ± 0.3% | 0.046 ± 0.045 | 88.4 ± 23.5 |
| anna_cov | off | n/a (0/3) | 4.8 ± 0.9% | 97.5 ± 0.8% | 2.0 ± 0.3% | -0.051 ± 0.040 | 105.2 ± 0.3 |
| anna_cov | on | n/a (0/3) | 4.8 ± 0.9% | 65.8 ± 55.6% | 2.0 ± 0.1% | -0.037 ± 0.036 | 72.6 ± 58.9 |

Values are means ± sample SD across seeds. Grokking step is the mean first step of qualifying streaks among hits. The CSV includes both phases, both MLP ranks, selectivity fractions, and retention drop.
