# Browser checks and recorded walkthrough

These optional development scripts use Playwright/Chromium. The Python app itself does not
need Node or a browser driver on Streamlit Cloud.

From the repository root, use the Playwright skill executor or install a local driver:

```powershell
npm install --no-save --no-package-lock playwright
npx playwright install chromium
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8510
# In another terminal:
node scripts/browser_qa.js
```

The default QA URL is localhost:8510. To test the public deployment:

```powershell
$env:TARGET_URL = 'https://causaltwin-decide-or-probe.streamlit.app/'
node scripts/browser_qa.js
```

The script checks all five tabs, rejects a malformed CSV, uploads the repository's explicitly
simulated example, runs discovery/forecast criticism, downloads the evidence JSON, and checks
the 390px mobile layout. It never uploads private files or claims a known field outcome.
The local export and screenshot are saved under results/. These are development artifacts.

To record the public app, run `node scripts/record_demo.js` and then
`python scripts/build_demo_video.py`. ffmpeg must be installed for MP4 conversion.
The recording is silent with visible captions and a transcript/SRT sidecar. It contains actual
browser interactions and live computation; only the caption overlay is added for viewers.
The renderer rejects a recording exceeding five minutes. Raw WEBM attempts stay local under
the ignored `deck/demo/raw/` directory; the final MP4/manifest/transcript are reviewable artifacts.
No real user review, voice recording or field intervention is fabricated.

Recording source and app commit are in `deck/demo/recording.json`. Check the portal's accepted
hosting URL before submission; a repository artifact is not a completed submission.
