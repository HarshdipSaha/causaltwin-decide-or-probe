# CausalTwin: Decide-or-Probe

SpectoV National Hackathon (SNH'26), AI track, challenge **SNH-AI-01 CausalTwin**. Build window: 1-6 December 2026.

> Every other tool gives you one confident answer. Ours tells you when the data can't decide, and which small, safe test settles it.

**Status: design only. No code yet, and no results.**

## The idea
Logged plant data usually fits several cause-and-effect explanations equally well. This system keeps all of them, then either:
- **decides:** recommends the smallest setpoint change that prevents failure in (nearly) every plausible explanation, or
- **probes:** proposes a small, safe test that separates the explanations, then decides.

It will be evaluated on simulated data-centre cooling plants with hidden true causes.

## Documents
| File | Contents |
|---|---|
| [docs/spec.md](docs/spec.md) | Architecture, benchmark, gates, plan |
| [docs/council-verdict.md](docs/council-verdict.md) | Design review that shaped the spec |
| [docs/ps-decision.md](docs/ps-decision.md) | Why this problem statement |
