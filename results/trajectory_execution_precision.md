# Prospective trajectory evaluation

Operational risk includes every requested seed; unavailable/excluded/error branches assigned risk 1 as a conservative convention, not an observed failure.

Requested seeds: 4; generator exclusions: 0; preparation errors: 0.

| Policy | Operational risk | Success | Verified coverage | Errors |
|---|---:|---:|---:|---:|
| full | 0.225 [0.032, 0.419] | 0.500 | 0.000 | 0 |
| map | 0.094 [0.006, 0.205] | 0.750 | 0.500 | 0 |
| robust | 0.200 [0.028, 0.372] | 0.500 | 0.000 | 0 |
| random | 0.235 [0.051, 0.419] | 0.500 | 0.000 | 0 |
| matched_map | 0.116 [0.030, 0.239] | 0.688 | 0.375 | 0 |

Intervals resample incidents after averaging their branches; hidden-plant MC and finite branch uncertainty remain. No field-safety coverage claim.

Primary differences are full minus MAP and full minus robust with 97.5% intervals each. Negative differences favor full. Other comparisons are secondary.
- full_minus_map: 0.132 [-0.027, 0.313], n=4.
- full_minus_robust: 0.025 [0.001, 0.051], n=4.
- full_minus_random: -0.009 [-0.028, 0.000], n=4.
- full_minus_matched_map: 0.109 [-0.019, 0.237], n=4.
