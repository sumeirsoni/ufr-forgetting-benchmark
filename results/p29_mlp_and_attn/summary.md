# MLP sweep

| Method | Phase 2 reg | Grokking step (hits) | Phase 1 z1 | Phase 1 z2 | Plasticity | Retention | Trunk grad cosine | Residual RankMe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sgd_baseline | off | n/a (0/3) | 97.4 ± 2.4% | 38.4 ± 39.0% | 99.9 ± 0.2% | 7.2 ± 5.3% | -0.004 ± 0.009 | 101.7 ± 3.0 |
| weight_decay | off | 2000 (3/3) | 100.0 ± 0.0% | 99.9 ± 0.2% | 100.0 ± 0.0% | 15.0 ± 12.6% | -0.015 ± 0.013 | 52.7 ± 13.6 |
| nuclear_norm | off | 2050 (2/3) | 100.0 ± 0.0% | 98.8 ± 2.0% | 100.0 ± 0.0% | 21.3 ± 15.5% | -0.013 ± 0.043 | 48.8 ± 2.8 |
| nuclear_norm | on | 2050 (2/3) | 100.0 ± 0.0% | 98.8 ± 2.0% | 100.0 ± 0.0% | 20.4 ± 14.6% | 0.008 ± 0.053 | 49.0 ± 2.6 |
| ufo | off | 2433 (3/3) | 100.0 ± 0.0% | 100.0 ± 0.1% | 100.0 ± 0.0% | 4.2 ± 0.9% | -0.012 ± 0.019 | 47.1 ± 5.3 |
| ufo | on | 2433 (3/3) | 100.0 ± 0.0% | 100.0 ± 0.1% | 100.0 ± 0.0% | 3.6 ± 0.7% | -0.005 ± 0.027 | 46.9 ± 4.8 |
| anna | off | 1833 (3/3) | 99.9 ± 0.2% | 98.5 ± 0.5% | 100.0 ± 0.0% | 6.6 ± 3.1% | 0.008 ± 0.012 | 55.6 ± 13.4 |
| anna | on | 1833 (3/3) | 99.9 ± 0.2% | 98.5 ± 0.5% | 100.0 ± 0.0% | 5.7 ± 2.4% | 0.019 ± 0.022 | 55.6 ± 13.1 |
| anna_cov | off | 2000 (3/3) | 99.9 ± 0.1% | 99.2 ± 0.6% | 100.0 ± 0.0% | 8.3 ± 4.8% | -0.006 ± 0.012 | 56.0 ± 11.9 |
| anna_cov | on | 2000 (3/3) | 99.9 ± 0.1% | 99.2 ± 0.6% | 100.0 ± 0.0% | 6.4 ± 2.2% | -0.001 ± 0.016 | 56.2 ± 11.7 |

Values are means ± sample SD across seeds. Grokking step is the mean first step of qualifying streaks among hits. The CSV includes both phases, both MLP ranks, selectivity fractions, and retention drop.
