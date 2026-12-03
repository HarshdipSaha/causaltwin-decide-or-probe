# Trajectory reliability implementation plan

**Goal:** Compare complete probe-and-fix trajectories with immediate action, diagnose confidence errors, demonstrate multi-world decisions, and provide actionable refusal explanations and an independent intervention benchmark.

**Authorization:** User approved this scope and requested implementation and push to main. Human operator feedback must remain pending until a real participant supplies it.

**Architecture:** Preserve frozen cooling-positive-ordered-v2 policy and all historical artifacts. Add a versioned trajectory selector and confidence module rather than silently modifying old evidence. Planning consumes observations and fitted worlds only; the hidden plant scores outcomes separately. A separate external-simulator adapter learns from transition logs and is clearly distinguished from cooling-engine transfer.

**Tech stack:** Python, NumPy, existing PCMCI+ engine and Streamlit; optional pinned external simulator dependency for offline independent evaluation.

## Tasks

- [ ] Reproduce seeds 537/545/550/614 as development examples; characterize failures, posterior collapse, residual/model-family limitations. Preserve historical manifests/results.
- [ ] Write failing behavioral tests for full-horizon probe scoring, elapsed-state propagation, immediate-action comparison, high absolute probe risk, and posterior numerical/confidence checks. Implement a separate trajectory policy; include immediate action, stabilize then investigate, and escalation alternatives with explicit accounting.
- [ ] Compare confidence remedies on separate development seeds only. Measure calibration separately from observational forecast checks. Do not claim that tempering or an empirical adjustment repairs missing causal mechanisms.
- [ ] Add operator explanation/export with assumptions, rejected alternatives, uncertainty, evidence needed, and monitoring/escalation next steps. Retain model-vs-empirical distinctions and pending human review.
- [ ] Verify an externally authored controllable simulator. Implement a small learned-model intervention adapter; compare frozen learned control against a basic engineering controller and no intervention using actual simulator steps. Record provenance, seeds, dependencies, limitations, action effort and failure outcomes. Never claim generic cooling-engine transfer if a separate adapter is required.
- [ ] Commit a prospective protocol before fresh evaluation: low/high ambiguity, latent confounding, changed mechanisms and short deadlines, MAP, robust no-probe, random probes, matched-observation MAP and full policy. Use a development-based precision/power rationale and bounded compute. Publish exclusions, all-seed operational metrics, coverage, missed recoverable incidents, harm, calibration, cost and timing. Report null/adverse outcomes.
- [ ] Run targeted regression tests then full suite; code/spec review, fix material findings; run app smoke/browser checks. Fix newline-sensitive evidence verification without changing historical recorded hashes.
- [ ] Update README and app to show current versus legacy policies/results, commit changes and push main after checking remote state.

## Verification

Use the existing interpreter `H:/augsepthacks/PAID SPEC HACK/.venv/Scripts/python.exe` in this isolated worktree. Meaningful tests must fail before new production behavior is implemented. Use frozen run scripts/manifests with no overwrite; development cohorts and the already-read confirmation cohort cannot count as fresh evidence.

## Acceptance

Implementation is complete when code runs, comparisons and uncertainty diagnostics are reproducible, external controls execute in the third-party simulator, explanations reach the UI, and reviewed commits are pushed. Improved outcomes are a scientific question, not a completion condition. Report failures and inconclusive comparisons candidly. Actual operator review remains a user-dependent follow-up.
