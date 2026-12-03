# Prospective trajectory evaluation

Operational risk includes every requested seed; unavailable/excluded/error branches assigned risk 1 as a conservative convention, not an observed failure.

Requested seeds: 80; generator exclusions: 10; preparation errors: 0.

| Policy | Operational risk | Success | Verified coverage | Errors |
|---|---:|---:|---:|---:|
| full | 0.360 [0.280, 0.437] | 0.466 | 0.178 | 0 |
| map | 0.346 [0.261, 0.426] | 0.500 | 0.175 | 0 |
| robust | 0.338 [0.258, 0.418] | 0.512 | 0.062 | 0 |
| random | 0.358 [0.281, 0.434] | 0.469 | 0.178 | 0 |
| matched_map | 0.368 [0.286, 0.444] | 0.444 | 0.294 | 0 |

Intervals resample incidents after averaging their branches; hidden-plant MC and finite branch uncertainty remain. No field-safety coverage claim.

Primary differences are full minus MAP and full minus robust with 97.5% intervals each. Negative differences favor full. Other comparisons are secondary.
- full_minus_map: 0.014 [-0.038, 0.069], n=80.
- full_minus_robust: 0.022 [-0.006, 0.056], n=80.
- full_minus_random: 0.002 [-0.023, 0.031], n=80.
- full_minus_matched_map: -0.008 [-0.044, 0.030], n=80.
