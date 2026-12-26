# ATTN sweep

| Method | Phase 2 reg | Grokking step (hits) | Phase 1 z2 | Plasticity | Retention | Trunk grad cosine | Residual RankMe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sgd_baseline | off | n/a (0/3) | 4.8 ± 1.0% | 97.6 ± 1.3% | 2.0 ± 0.3% | -0.006 ± 0.004 | 109.0 ± 0.9 |
| weight_decay | off | n/a (0/3) | 5.4 ± 1.0% | 97.8 ± 0.9% | 2.2 ± 0.4% | 0.005 ± 0.005 | 108.5 ± 2.3 |
| nuclear_norm | off | n/a (0/3) | 8.4 ± 4.6% | 98.9 ± 0.3% | 2.2 ± 0.1% | -0.002 ± 0.011 | 104.9 ± 4.4 |
| nuclear_norm | on | n/a (0/3) | 8.4 ± 4.6% | 99.0 ± 0.3% | 2.1 ± 0.1% | -0.001 ± 0.011 | 104.6 ± 4.5 |
| ufo | off | n/a (0/3) | 10.5 ± 6.6% | 96.2 ± 2.8% | 2.6 ± 0.3% | -0.007 ± 0.009 | 107.1 ± 4.9 |
| ufo | on | n/a (0/3) | 10.5 ± 6.6% | 96.2 ± 2.8% | 2.7 ± 0.3% | -0.007 ± 0.010 | 107.1 ± 4.8 |
| anna | off | n/a (0/3) | 21.6 ± 7.9% | 96.1 ± 2.1% | 5.3 ± 1.9% | -0.003 ± 0.001 | 104.2 ± 3.8 |
| anna | on | n/a (0/3) | 21.6 ± 7.9% | 96.1 ± 1.9% | 6.0 ± 4.2% | 0.002 ± 0.003 | 104.8 ± 4.1 |
| anna_cov | off | n/a (0/3) | 21.3 ± 14.1% | 98.1 ± 1.5% | 5.3 ± 2.9% | -0.009 ± 0.024 | 100.1 ± 6.5 |
| anna_cov | on | n/a (0/3) | 21.3 ± 14.1% | 97.9 ± 2.1% | 4.8 ± 3.1% | 0.001 ± 0.012 | 100.2 ± 6.7 |

Values are means ± sample SD across seeds. Grokking step is the mean first step of qualifying streaks among hits. The CSV includes both phases, both MLP ranks, selectivity fractions, and retention drop.
