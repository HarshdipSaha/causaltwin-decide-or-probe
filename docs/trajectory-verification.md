# Verification and release notes

Verified on 3 December 2026 in an isolated Windows worktree using Python 3.12.

- Full suite: `python -m pytest -q` — **144 passed in 24.12 seconds**, including prospective raw-case accounting, exact matched transcripts, frozen-source verification, operator explanations, newline portability and independent simulator checks.
- Initial baseline reproduced the Windows hash-test failure; exact/LF/CRLF-equivalent verification now passes while changed content still fails. Historical recorded hashes were not rewritten.
- Review reproduced and corrected release-residual carry, lag-three history loss, unequal nested validation and posterior-mixture outcome scoring. The final outcome-blind engineering review found no additional blocking defect; approximations are recorded in the diagnosis document.
- Local Playwright: all six app tabs, actual 1,906-row synthetic CSV upload, live discovery, structured operator export, desktop/mobile layout and no Streamlit exceptions passed.
- Final Playwright with completed fresh artifacts: trajectory replay, model-only structured explanation download, explicit simulator-outcome reveal, fresh scoreboard and mobile layout passed.
- The collaborative browser snapshot failed twice with `Preview automation snapshot timed out after 15000ms.` Local Playwright was used as the fallback.

The fresh cooling study retained all 80 requested seeds: 70 eligible generated incidents, 10 generator exclusions, zero preparation or policy errors, and 980 executed/scored policy branches. The source stayed equal to the committed freeze throughout. Full-policy primary risk comparisons did not establish improvement over MAP or immediate robust action; model overconfidence remains.

The separate frozen Pendulum study executed 240 episodes and 24,000 external simulator steps. Learned control and PD shared the same 1/80 failure; no reliability gain was established. The unsafe frozen fallback and outlier-sensitive effort result are preserved, not tuned away.

The new trajectory policy is presented as saved experimental simulation evidence. Uploaded logs retain immediate-action analysis and observational readiness checks, with the new actionable explanation. No live plant commands, external messages, real operator approval or human usability feedback were generated. Human operator review remains pending.
