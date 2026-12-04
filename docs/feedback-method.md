# Act, observe, correct: implemented scope

This experiment follows research on predictive safety filters and baseline-relative improvement: act with the incumbent first, then require evidence before changing it. It does not implement those papers' invariant sets or bounded-model assumptions. [Predictive safety filters](https://arxiv.org/abs/1812.05506), [SafeMPC](https://arxiv.org/abs/1803.08287), and [causal falsification](https://jmlr.org/papers/v27/24-1752.html) motivate the design and its limits.

The controller starts the robust cooling command immediately, observes two minutes, updates its fitted-world posterior, and selects at most one correction. All settings remain relative to the original incident baseline; continuing a command never adds its increment twice. Switching levers releases the earlier command. The evaluator preserves actual prefix failures and scores the remaining physical episode.

After selecting a candidate using separate screening noise, draw 1,024 independent validation pairs under the fixed posterior. Each paired difference is the posterior-weighted correction failure indicator minus incumbent failure indicator, bounded in [-1,1]. Common random noise is allowed within each pair. With unbiased variance s² and delta=0.05, use:

`upper = mean(d) + sqrt(2*s²*log(2/delta)/M) + 14*log(2/delta)/(3*(M-1))`.

This is [Maurer–Pontil, COLT 2009, Theorem 4](https://www.cs.mcgill.ca/~colt2009/papers/012.pdf), rescaled from [0,1]. It applies to the fixed selected pair and independent Monte Carlo indices. A rejected pair does not trigger another search using the same validation sample.

Require upper <=0.01, conservative modeled utility gain >0.1, and a checked-world point no-harm screen. Otherwise retain the incumbent. At zero observed paired difference, the bound is about0.01683: unchanged outcomes alone cannot pass the risk guard. Costs are duration-weighted illustrative effort, not money or energy. An incumbent with high modeled risk is explicitly not called a feasible safe backup.

The guarantee concerns sampling error in the specified fitted mixture only. It does not cover missing mechanisms, causal validity, the complete adaptive policy, or field safety. Released-actuator residuals retain the existing declared approximation. The experiment compares guarded versus unguarded feedback, unchanged immediate action, and tuned sensor-only PD; it does not isolate posterior updating from state feedback. That additional ablation is outside this bounded iteration.

Historical studies remain frozen. A new prospective study uses disjoint incidents and a precommitted protocol. A positive result would support this simulator task, not an official competition rank. Human operator review remains pending.
