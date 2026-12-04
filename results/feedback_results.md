# Frozen feedback evaluation

All requested incidents included. Unavailable/excluded/error branches count as risk1 and zero success/coverage by conservative convention, not as observed failures.

| Policy | Risk | Success | Corrections | Cost | Errors |
|---|---:|---:|---:|---:|---:|
| guarded | 0.370 [0.282,0.460] | 0.525 | 0.038 | 1.082 | 0 |
| unguarded | 0.389 [0.303,0.475] | 0.478 | 0.818 | 0.682 | 0 |
| robust_immediate | 0.371 [0.284,0.461] | 0.519 | 0.000 | 1.071 | 0 |
| engineering_pd | 0.372 [0.287,0.458] | 0.519 | 0.027 | 2.215 | 0 |

Bootstrap resamples incident means, retaining their prefix branches as a cluster. Model-risk calibration is conditional on surviving prefixes; branch averaging estimates adaptive whole-episode risk.

Primary risk differences are guarded minus immediate robust and guarded minus engineering PD, with 97.5% intervals each. Negative values favor guarded. Unguarded comparison is secondary.
- guarded_minus_robust_immediate: -0.002 [-0.005,0.001]; n=80.
- guarded_minus_engineering_pd: -0.002 [-0.061,0.050]; n=80.
- guarded_minus_unguarded: -0.019 [-0.033,-0.007]; n=80.
