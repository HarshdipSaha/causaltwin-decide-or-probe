# Development choice of paired model-risk bound

Before inspecting the exact-discordance development comparison, fix this rule:

- Both methods use delta0.05 and independently validate exactly one selected pair in the fitted mixture. The confidence level is unchanged.
- Compare Bernstein and exact-discordance runs on the same development41000–41015 incidents/branches. Keep all exclusions and errors.
- Choose exact-discordance for the prospective experiment only if it makes at least one correction, lowers development `30*mean operational risk + mean duration-weighted cost`, increases mean development risk by no more than0.01, and does not lower action coverage. Otherwise retain Bernstein as the experimental guard and publish why the tighter candidate failed the development rule.
- The preceding criterion is development selection only. It is neither a statistical safety guarantee nor a prospective result. No fresh42000+ incident may inform this choice.

The first Bernstein run made no corrections. Its finite-sample range remainder alone was0.01683 with1024 samples, above the modeled0.01 risk-increase tolerance. This is conservatism of that bound, not evidence that every correction is harmful.

The exact alternative independently samples one fitted world per validation index from the frozen posterior. Candidate and incumbent then supply signed discordances: +1 only when the correction fails, -1 only when incumbent fails, otherwise0. The modeled risk difference is `P(+1)-P(-1)`. One-sided Clopper–Pearson upper/lower limits with failure budgets delta/2 each give a union-bound upper limit on that difference, even though the two discordance counts are dependent. The candidate, incumbent, observation context and posterior are fixed before these samples.

## Completed development decision

The exact guard changed 12.5% of executed branches. Its all-requested mean risk was0.37266 versus0.36152 for incumbent retention, a rise of0.01113; duration-weighted executed cost fell from1.05114 to0.99381, a saving of only0.05733. It fails both the maximum0.01 development risk-increase criterion and the objective criterion (risk cost30 outweighs the effort saving). Coverage was unchanged. Therefore **retain Bernstein for the prospective experiment**, preserve both development runs, and do not promote the exact alternative. The original guard's zero development corrections is reported as such, not claimed as a demonstrated improvement.

[SciPy's exact interval documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) identifies the Clopper–Pearson construction. With no discordances in1024 draws, the positive-event upper limit is about0.00360 rather than zero. The method is not uniformly tighter than Bernstein and still does not bound model error, causal validity, every individual world, the adaptive whole policy or field safety.
