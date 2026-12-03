# Operator review guide — feedback pending

No operator review has been conducted or claimed. Use the public demo:
https://causaltwin-decide-or-probe.streamlit.app/

Ask a facilities engineer, technician, SRE or other intended user to try the three labelled
examples without coaching. Obtain permission before recording identifiable feedback.

Tasks:
1. Identify the incident and the controls available to change it.
2. Try a smaller intervention; explain how predicted rack and sensor behavior changes.
3. Explain the difference between DECIDE, UNVERIFIED and ABSTAIN in their own words.
4. State whether they would act, ask for evidence, or escalate, and why.
5. Reveal the outcome. Identify where the model was wrong or overconfident.
6. In Analyse logs, distinguish held-out forecast performance from support for a proposed
   intervention. Explain why good forecast coverage can coexist with an out-of-range warning.
7. Read **Operator next steps** and identify the proposed action, assumptions and responsible
   person. Locate why an alternative was rejected and distinguish a failed numerical check
   from a passing candidate that the policy did not select.
8. For an uncertain or abstaining recommendation, name the next action: continue existing
   controls with monitoring when the model no-change baseline passes, or follow the site
   incident procedure and investigate when no supported action is available. Explain why
   abstention is not evidence that doing nothing is safe.
9. Name the evidence that could change the recommendation, the signals to monitor at the
   next minute, and a concrete escalation trigger. Explain why a current measured threshold
   breach takes priority over a low future model-risk estimate.
10. Download the operator explanation or analysis JSON. Find `original_verdict`,
    `empirical_intervention_safety` and `operator_review`; explain why a model verdict,
    observational forecast coverage and demonstrated intervention safety are different.
11. On **Trajectory policy**, compare acting now with investigating or stabilizing
    first. Identify which displayed risk covers the complete sequence, which risk
    is conditional on the observed branch, and which outcome is revealed only
    after requesting simulator truth. Explain why this replay is not a live-upload
    trajectory decision or field validation.
12. On **Scoreboard**, identify an adverse or inconclusive result and its uncertainty.
    Locate the independent simulator's failed fallback, distinguish it from the
    cooling model, and explain why matching failure counts does not prove safety
    or equivalent reliability.

Record time to understand the recommendation, task completion, misunderstandings,
unprompted questions, and one requested change. Separate observations from interpretation.
Report participant role and sample size with consent. A single review is formative feedback,
not proof of usability or operational safety. Do not substitute an AI persona for a real user.

The explanation and export are implemented, but the tasks above have not been performed
with a real participant. `PENDING_REAL_HUMAN_REVIEW` is an explicit status, not a claim of
approval. Do not fill in hypothetical responses or contact a participant automatically.
The study owner must arrange the review, consent and any site-specific intervention study.

Use a separate record per participant with these blank fields:

| Field | To be completed after a real review |
| --- | --- |
| Participant role / consent | Pending |
| Date, app version, scenario | Pending |
| Tasks completed and time to understand | Pending |
| Participant's interpretation of model risk vs safety | Pending |
| Their next step for UNVERIFIED / ABSTAIN | Pending |
| Counterevidence and escalation trigger they identified | Pending |
| Misunderstandings and verbatim feedback with consent | Pending |
| Requested change, observer notes, interpretation | Pending |
