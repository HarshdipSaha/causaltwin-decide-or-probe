# Prospective trajectory evaluation

Operational risk includes every requested seed; unavailable/excluded/error branches assigned risk 1 as a conservative convention, not an observed failure.

Requested seeds: 1; generator exclusions: 0; preparation errors: 0.

| Policy | Operational risk | Success | Verified coverage | Errors |
|---|---:|---:|---:|---:|
| full | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 0 |
| map | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 0 |
| robust | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 0 |
| random | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 0 |
| matched_map | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 0 |

Intervals resample incidents after averaging their branches; hidden-plant MC and finite branch uncertainty remain. No field-safety coverage claim.

Primary differences are full minus MAP and full minus robust with 97.5% intervals each. Negative differences favor full. Other comparisons are secondary.
- full_minus_map: 0.000 [0.000, 0.000], n=1.
- full_minus_robust: 0.000 [0.000, 0.000], n=1.
- full_minus_random: 0.000 [0.000, 0.000], n=1.
- full_minus_matched_map: 0.000 [0.000, 0.000], n=1.
