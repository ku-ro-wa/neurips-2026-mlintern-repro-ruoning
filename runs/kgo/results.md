| H | seeds | ours mean ± std | paper KGO | paper K2VAE (published) |
|---|---|---|---|---|
| 96 | 5 | 0.1338 ± 0.0009 | 0.134 ± 0.001 | 0.162 ± 0.009 |
| 192 | 5 | 0.1552 ± 0.0019 | 0.155 ± 0.002 | 0.186 ± 0.018 |
| 336 | 5 | 0.1734 ± 0.0019 | 0.173 ± 0.002 | 0.257 ± 0.023 |
| 720 | 5 | 0.1773 ± 0.0016 | 0.177 ± 0.002 | 0.28 ± 0.014 |

Horizon average: ours 0.1599, paper KGO 0.160, K2VAE 0.221.
Checks: {'a_avg_below_0.20': True, 'b_outside_1sd_K2VAE_H96_H192': True}
