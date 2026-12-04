# Development feedback diagnostics

All requested incidents included. Unavailable/excluded/error branches count as risk1 and zero success/coverage by conservative convention, not as observed failures.

| Policy | Risk | Success | Corrections | Cost | Errors |
|---|---:|---:|---:|---:|---:|
| guarded | 0.362 [0.192,0.540] | 0.531 | 0.000 | 1.051 | 0 |
| unguarded | 0.424 [0.272,0.585] | 0.359 | 0.893 | 0.686 | 0 |
| robust_immediate | 0.362 [0.192,0.540] | 0.531 | 0.000 | 1.051 | 0 |
| engineering_pd | 0.323 [0.165,0.497] | 0.562 | 0.000 | 2.244 | 0 |

Bootstrap resamples incident means, retaining their prefix branches as a cluster. Model-risk calibration is conditional on surviving prefixes; branch averaging estimates adaptive whole-episode risk.

Primary risk differences are guarded minus immediate robust and guarded minus engineering PD, with 97.5% intervals each. Negative values favor guarded. Unguarded comparison is secondary.
- guarded_minus_robust_immediate: 0.000 [0.000,0.000]; n=16.
- guarded_minus_engineering_pd: 0.038 [-0.121,0.219]; n=16.
- guarded_minus_unguarded: -0.063 [-0.130,0.004]; n=16.
