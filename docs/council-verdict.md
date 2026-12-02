# LLM council verdict: CausalTwin "Decide-or-Probe" (1 Dec 2026)

Process: 5 advisors (Contrarian, First Principles, Expansionist, Outsider, Executor) → 5 anonymous peer reviews → chairman. The spec (`docs/spec.md`) implements this verdict.

## Agreed by all
- Domain: data-centre cooling.
- Simulator-only scoring; Tennessee Eastman for graph recovery on one slide; drop CMAPSS and causRCA.
- Cut LangGraph, copilot chat, DoWhy/EconML, real streaming. Write our own do()-rollout.
- The win is "no confident fix that turns out wrong", proved on a scoreboard against hidden plants, ties included.
- Day-1 go/no-go before any UI.

## Clashes and how they were resolved
- **LLM claims ledger:** out of the scored path, because an LLM reading a manual we wrote recovers the graph we wrote (Contrarian). Day-5 illustration at most.
- **Go/no-go:** oracle worlds first (tests the plant), then learned worlds (tests the pipeline), both with equal probe budgets.
- **Probe score:** reduction in *decision* regret, not outcome variance or graph uncertainty.
- **UI:** Streamlit, not Next.js.
- **Worlds:** equivalence-class extensions and confounder variants; bootstrap only as weighted variants; no functional-form worlds.

## Blind spots caught in peer review
1. **Identification.** With exogenous levers, P(Y|do X) = P(Y|X) and the method's advantage vanishes. Levers must respond to plant state (supervisor rule).
2. **Valid worlds.** Only Meek-consistent DAG extensions count; no new v-structures, no cycles.
3. **Shift vs do.** Intervene on setpoints; a controller cancels actuator shifts.
4. **Confounder worlds** can't be fitted from observational data. Construct them as covariance-preserving variants with a fixed prior.
5. **Probe power and time cost.** Size probes against noise; act or abstain when time-to-failure is short.
6. **Calibration plot.**
7. **Logged events as free experiments.**
8. **Price-of-robustness curve.**
9. **Statistics.** Paired same-seed bootstrap CIs.
10. **Windows setup risk.** Ship one command with precomputed results.

Added while writing the spec: data is logged per minute while the loops react in seconds, so control links look same-step. Otherwise PCMCI+ orients them by timing and the ambiguity disappears.

## Fallback pitch
If probing doesn't beat random probes: "CausalTwin-Bench + Decide-or-Abstain: the standard PCMCI pipeline harms the plant in N% of seeds; ours refuses when data can't decide, and its confidence is calibrated."

## First action
Write `plant.py` with the state-responsive supervisor and setpoint interventions. Hand-code the oracle worlds and run gate 1 on 30 seeds before any discovery or UI code.

## Change after the council (1 Dec, not re-reviewed)
At the user's request, Jev entered the scored path to read maintenance notes. This changes the ruling that kept language models out of scoring. The council's objection (a model reading a manual we wrote recovers our graph) is handled by: the reader never sees the graph; notes state events, not causal structure; writer and reader are different models; a hand-written set; a wrong-note sweep; and Gate J. See spec §6.

