# Feedback experiment verification, 4 December 2026

Research used primary papers on predictive safety filters, SafeMPC, baseline-relative improvement and causal twin falsification. Implementation differs from the research proposal as described in feedback-method.md; no formal field-safety guarantee or competition-rank claim is imported from the papers.

The selected controller was committed at19a57d7 and the prospective80-incident freeze atbe83234 before fresh execution. The engineering controller was selected only from development data. The exact-discordance alternative was rejected by a development rule before the fresh cohort; its artifacts remain visible. No frozen source/configuration changed during fresh execution.

Validation:

- Full suite with completed prospective evidence: **172 passed in36.35seconds**.
- After final replay-example ordering: targeted UI/app/raw-evidence checks **9 passed in23.29seconds**.
- Browser pending state, completed feedback replay, model-only explanation download, explicit simulator reveal, desktop/mobile layout and absence of Streamlit exceptions passed.
- The shared preview snapshot twice returned `Preview automation snapshot timed out after 15000ms.` Local Playwright was the fallback. Reusable QA is in `scripts/browser_feedback_qa.js`; set TARGET_URL and PROJECT_ROOT as needed and run through an environment with Playwright.
- Outcome-blind engineering review approved the frozen implementation. It verified absolute anchoring, incumbent continuity, short deadlines, first-prefix-failure stopping, elapsed effort accounting, independent selected-pair validation and the planner/hidden-plant boundary.

The fresh study requested80 incidents, generated66 eligible incidents and had14 generator exclusions, zero preparation errors and zero policy errors. Every active method had264 scored branches. The guard accepted10 corrections. Primary comparisons did not establish lower risk than incumbent continuation or tuned engineering control. The prespecified secondary comparison favored guarded over unguarded feedback; this does not establish field safety or global superiority.

The saved UI prioritizes a recorded correction as an explicitly post-evaluation illustration; all available incidents remain selectable, and aggregate evidence is unchanged. The controller remains experimental. Uploaded logs retain immediate-action analysis. Human operator feedback is pending, and no external messages or physical plant commands were sent.
