# Decision validation and evidence implementation plan

Goal: make final recommendations auditable and make the demo explain uncertainty honestly.

Approved scope: the user's requested validation fix, fair MAP comparator, outcome coverage,
calibration, measured performance, interactive demo and evidence updates. Avoid unrelated features.

Architecture: keep the existing risk matrix and candidate grid. Validate the actual returned
candidate; only upgrade for the margin when the upgraded action also passes. Worst-case and
no-harm checks cover worlds with posterior weight >=5%; weighted risk uses every world.
DECIDE means model-verified, never a guarantee about the hidden plant. UNVERIFIED is a best
guess and ABSTAIN means no action. Preserve historical runs and generated demo artifacts.

Tech stack: Python, numpy, tigramite, Streamlit, pytest; replay stays light and key-free.

- [x] Preserve the current margin experiment, risk logging and 200–299 run as historical evidence.
- [x] Add regression tests for changed margin risk, unsafe upgrades, and diffuse world weights;
      implement final-action revalidation and accurate estimates; run tests and commit.
- [x] Add best-supported extension (MAP, no probes), identical information/candidates/M/margin;
      test its selection. Add coverage, calibration and per-policy timing/RSS reporting.
- [x] Commit frozen protocol before running seeds 300–399 once, with no note API calls.
      Evaluate oracle, correlational, random single graph, MAP, robust-no-probes and probing.
- [x] Rebuild replay examples from corrected code with candidate trajectories and risk tables.
      Provide success, uncertain and failure examples; hide outcomes until explicitly revealed.
- [x] Show all benchmark rounds, verification coverage and confidence intervals in the app;
      update README and deck claims. Prepare an operator review guide, with feedback pending.
- [x] Run regression suite, Streamlit AppTest, browser checks, reviewer audit; push distinct commits
      and check the supplied public deployment.

No real operator review is claimed. Historical result JSON files remain unchanged.
Fresh evaluation protocol must record commit/config, seeds, exclusions and errors; missing
metrics in historical runs must remain missing, not inferred as zero.

Completed: frozen run 16f376a, 100 seeds, 85 eligible, zero errors. Reviewer audited final-action validation, MAP selection, replay consistency and reporting. Twenty-six tests pass, including Streamlit interaction checks. Real operator feedback remains pending. Example labels intentionally disclose outcome category; numeric outcomes require reveal.
