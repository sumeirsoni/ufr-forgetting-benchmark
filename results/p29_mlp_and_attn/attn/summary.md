# ATTN sweep

| Method | Phase 2 reg | Grokking step (hits) | Phase 1 z1 | Phase 1 z2 | Plasticity | Retention | Trunk grad cosine | Residual RankMe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sgd_baseline | off | n/a (0/3) | 97.4 ± 2.4% | 38.3 ± 39.1% | 99.9 ± 0.1% | 7.1 ± 5.4% | -0.005 ± 0.009 | 101.6 ± 2.9 |
| weight_decay | off | 1933 (3/3) | 100.0 ± 0.0% | 99.8 ± 0.2% | 100.0 ± 0.0% | 16.6 ± 11.4% | -0.017 ± 0.010 | 53.7 ± 13.1 |
| nuclear_norm | off | 2200 (2/3) | 95.7 ± 7.4% | 69.8 ± 52.3% | 100.0 ± 0.0% | 8.0 ± 8.0% | 0.011 ± 0.073 | 43.2 ± 9.7 |
| nuclear_norm | on | 2200 (2/3) | 95.7 ± 7.4% | 69.8 ± 52.3% | 100.0 ± 0.0% | 8.1 ± 8.0% | 0.011 ± 0.075 | 43.2 ± 9.7 |
| ufo | off | 1600 (2/3) | 100.0 ± 0.0% | 98.4 ± 1.5% | 100.0 ± 0.0% | 15.2 ± 10.5% | -0.004 ± 0.028 | 55.7 ± 14.1 |
| ufo | on | 1600 (2/3) | 100.0 ± 0.0% | 98.4 ± 1.5% | 100.0 ± 0.0% | 15.8 ± 10.8% | -0.003 ± 0.024 | 56.1 ± 13.4 |
| anna | off | n/a (0/3) | 70.3 ± 50.9% | 36.4 ± 54.3% | 100.0 ± 0.0% | 4.4 ± 1.8% | 0.026 ± 0.031 | 62.0 ± 10.8 |
| anna | on | n/a (0/3) | 70.3 ± 50.9% | 36.4 ± 54.3% | 100.0 ± 0.0% | 3.9 ± 0.3% | 0.031 ± 0.046 | 64.6 ± 9.3 |
| anna_cov | off | 2700 (1/3) | 99.9 ± 0.1% | 95.7 ± 3.9% | 100.0 ± 0.0% | 9.3 ± 2.6% | -0.005 ± 0.051 | 64.4 ± 3.5 |
| anna_cov | on | 2700 (1/3) | 99.9 ± 0.1% | 95.7 ± 3.9% | 100.0 ± 0.0% | 7.6 ± 3.2% | 0.044 ± 0.050 | 67.1 ± 2.0 |

Values are means ± sample SD across seeds. Grokking step is the mean first step of qualifying streaks among hits. The CSV includes both phases, both MLP ranks, selectivity fractions, and retention drop.
